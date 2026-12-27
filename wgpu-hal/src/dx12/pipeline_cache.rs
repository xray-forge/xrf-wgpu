//! Compiled shaders kept between runs, as this backend's [`PipelineCache`].
//!
//! D3D12 drivers already keep the pipelines they compile on disk. What each run repeats is
//! compiling HLSL into the bytecode a driver takes, so that is what the cache holds.

use alloc::{format, vec::Vec};

use hashbrown::HashMap;
use wgpu_sync::Mutex;
use windows::Win32::Security::Cryptography;

use super::{shader_compilation::CompilerContainer, CompiledShader, ShaderCacheKey};
use crate::auxil::dxgi::result::HResult as _;

/// Raised when the layout of the cache's data changes.
const FORMAT: u32 = 1;

/// How many times in a row the data may be loaded without a pipeline using a shader before the
/// shader leaves it.
///
/// More than one, because an application may write its data before it made every pipeline, and
/// several may share one file.
const MAX_UNUSED_LOADS: u8 = 8;

/// Identifies a shader by everything its bytecode depends on but the compiler itself, which
/// [`validation_key`] covers.
///
/// A cryptographic hash, because the bytecode found by it runs in place of the shader's own: no
/// shader can be written to be taken for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct ShaderDigest([u8; 32]);

impl ShaderDigest {
    /// `options` is what [`CompilerContainer::options`] returns.
    ///
    /// As in [`ShaderCacheKey`], the module's label is left out: it only reaches debug info.
    pub(super) fn new(key: &ShaderCacheKey, options: &[u8]) -> Result<Self, crate::DeviceError> {
        let fields = [
            naga::back::hlsl::shader_stage_to_hlsl_str(key.stage).as_bytes(),
            key.shader_model.to_str().as_bytes(),
            key.entry_point.as_bytes(),
            options,
            key.source.as_bytes(),
        ];

        let mut data = Vec::with_capacity(fields.iter().map(|field| 8 + field.len()).sum());
        for field in fields {
            // The length keeps neighboring fields from running together.
            data.extend_from_slice(&(field.len() as u64).to_le_bytes());
            data.extend_from_slice(field);
        }

        sha256(&data).map(Self)
    }
}

struct CachedShader {
    bytecode: CompiledShader,
    /// How many times in a row the data was loaded, this time included, without a pipeline using
    /// the shader.
    unused_loads: u8,
}

/// Bytecode of the shaders compiled in this run and of those loaded from the data of earlier ones.
pub struct PipelineCache {
    shaders: Mutex<HashMap<ShaderDigest, CachedShader>>,
}

impl crate::DynPipelineCache for PipelineCache {}

impl core::fmt::Debug for PipelineCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PipelineCache").finish_non_exhaustive()
    }
}

impl PipelineCache {
    /// Creates a cache from what [`Self::get_data`] returned, or an empty one.
    ///
    /// Damaged data also gives an empty cache, as a Vulkan driver does with data it cannot use.
    pub(super) fn new(data: Option<&[u8]>) -> Result<Self, crate::DeviceError> {
        let shaders = match data {
            Some(data) => Self::read(data)?.unwrap_or_else(|| {
                log::warn!("The pipeline cache data is damaged, so the cache starts empty");
                HashMap::new()
            }),
            None => HashMap::new(),
        };

        Ok(Self {
            shaders: Mutex::new(shaders),
        })
    }

    /// Reads the data's shaders, or returns `None` if it is not exactly what was written.
    fn read(
        data: &[u8],
    ) -> Result<Option<HashMap<ShaderDigest, CachedShader>>, crate::DeviceError> {
        let Some((checksum, shaders)) = data.split_first_chunk::<32>() else {
            return Ok(None);
        };
        if *checksum != sha256(shaders)? {
            return Ok(None);
        }

        Ok(Self::parse(shaders))
    }

    fn parse(mut data: &[u8]) -> Option<HashMap<ShaderDigest, CachedShader>> {
        let mut shaders = HashMap::new();

        while !data.is_empty() {
            let (digest, rest) = data.split_first_chunk::<32>()?;
            let (&unused_loads, rest) = rest.split_first()?;
            let (length, rest) = rest.split_first_chunk::<4>()?;
            let (bytecode, rest) = rest.split_at_checked(u32::from_le_bytes(*length) as usize)?;

            shaders.insert(
                ShaderDigest(*digest),
                CachedShader {
                    bytecode: bytecode.into(),
                    unused_loads: unused_loads.saturating_add(1),
                },
            );
            data = rest;
        }

        Some(shaders)
    }

    /// Returns the shaders to load in the next run, ordered so that equal caches give equal data.
    pub(super) fn get_data(&self) -> Result<Vec<u8>, crate::DeviceError> {
        let mut shaders: Vec<_> = self
            .shaders
            .lock()
            .iter()
            .filter(|(_, shader)| shader.unused_loads <= MAX_UNUSED_LOADS)
            .map(|(digest, shader)| (*digest, shader.unused_loads, shader.bytecode.clone()))
            .collect();
        shaders.sort_unstable_by_key(|&(digest, ..)| digest);

        // The checksum goes first, once what it covers is written.
        let mut data = alloc::vec![0; 32];
        for (digest, unused_loads, bytecode) in shaders {
            let bytecode = bytecode.as_slice();
            data.extend_from_slice(&digest.0);
            data.push(unused_loads);
            data.extend_from_slice(&(bytecode.len() as u32).to_le_bytes());
            data.extend_from_slice(bytecode);
        }
        let checksum = sha256(&data[32..])?;
        data[..32].copy_from_slice(&checksum);

        Ok(data)
    }

    /// Returns the shader `digest` identifies, calling `compile` if the cache does not hold it.
    pub(super) fn get_or_compile<E>(
        &self,
        digest: ShaderDigest,
        compile: impl FnOnce() -> Result<CompiledShader, E>,
    ) -> Result<CompiledShader, E> {
        if let Some(shader) = self.shaders.lock().get_mut(&digest) {
            shader.unused_loads = 0;
            return Ok(shader.bytecode.clone());
        }

        // The lock is not held here, as other threads create pipelines meanwhile. Two that miss
        // the same shader both compile it.
        let bytecode = compile()?;
        self.shaders.lock().insert(
            digest,
            CachedShader {
                bytecode: bytecode.clone(),
                unused_loads: 0,
            },
        );

        Ok(bytecode)
    }
}

/// Returns a key that differs where the data's layout or the compiler does.
///
/// Bytecode depends on no driver, so unlike on Vulkan a driver's update keeps the data.
pub(super) fn validation_key(compiler: &CompilerContainer) -> Option<[u8; 16]> {
    let hash = sha256(format!("{FORMAT} {}", compiler.version()).as_bytes()).ok()?;
    hash.first_chunk().copied()
}

fn sha256(data: &[u8]) -> Result<[u8; 32], crate::DeviceError> {
    let mut hash = [0; 32];
    unsafe {
        Cryptography::BCryptHash(
            Cryptography::BCRYPT_SHA256_ALG_HANDLE,
            None,
            data,
            &mut hash,
        )
    }
    .ok()
    .into_device_result("BCryptHash")?;
    Ok(hash)
}

#[cfg(test)]
mod tests {
    use alloc::{borrow::ToOwned as _, vec::Vec};
    use core::convert::Infallible;

    use naga::back::hlsl::ShaderModel;

    use super::{sha256, PipelineCache, ShaderDigest, MAX_UNUSED_LOADS};
    use crate::dx12::{CompiledShader, ShaderCacheKey};

    const FIRST: ShaderDigest = ShaderDigest([1; 32]);
    const SECOND: ShaderDigest = ShaderDigest([2; 32]);

    fn load(data: &[u8]) -> PipelineCache {
        PipelineCache::new(Some(data)).unwrap()
    }

    /// Adds a shader the cache must not hold yet.
    fn compile(cache: &PipelineCache, digest: ShaderDigest, bytecode: &[u8]) {
        let mut is_compiled = false;
        let shader = cache.get_or_compile(digest, || {
            is_compiled = true;
            Ok::<CompiledShader, Infallible>(bytecode.into())
        });
        assert!(is_compiled);
        assert_eq!(shader.unwrap().as_slice(), bytecode);
    }

    /// Returns a shader without compiling it, or `None` if the cache does not hold it.
    fn find(cache: &PipelineCache, digest: ShaderDigest) -> Option<Vec<u8>> {
        let shader = cache.get_or_compile(digest, || Err(()));
        shader.ok().map(|shader| shader.as_slice().to_vec())
    }

    #[test]
    fn loaded_shaders_are_not_compiled() {
        let cache = PipelineCache::new(None).unwrap();
        compile(&cache, SECOND, &[4, 5]);
        compile(&cache, FIRST, &[3]);
        let data = cache.get_data().unwrap();

        let loaded = load(&data);
        assert_eq!(find(&loaded, FIRST).unwrap(), [3]);
        assert_eq!(find(&loaded, SECOND).unwrap(), [4, 5]);
        assert!(find(&loaded, ShaderDigest([3; 32])).is_none());
        assert_eq!(loaded.get_data().unwrap(), data);
    }

    #[test]
    fn shaders_unused_for_long_leave() {
        let cache = PipelineCache::new(None).unwrap();
        compile(&cache, FIRST, &[3]);
        compile(&cache, SECOND, &[4]);
        let mut data = cache.get_data().unwrap();

        for _ in 0..MAX_UNUSED_LOADS {
            let cache = load(&data);
            assert!(find(&cache, SECOND).is_some());
            data = cache.get_data().unwrap();
        }
        // Being used once starts the count again.
        assert!(find(&load(&data), FIRST).is_some());

        let cache = load(&data);
        assert!(find(&cache, SECOND).is_some());
        let cache = load(&cache.get_data().unwrap());
        assert!(find(&cache, FIRST).is_none());
        assert!(find(&cache, SECOND).is_some());
    }

    #[test]
    fn damaged_data_gives_an_empty_cache() {
        let cache = PipelineCache::new(None).unwrap();
        compile(&cache, FIRST, &[3, 4, 5]);
        let data = cache.get_data().unwrap();

        for length in 0..data.len() {
            compile(&load(&data[..length]), FIRST, &[6]);
        }
        for index in 0..data.len() {
            let mut data = data.clone();
            data[index] ^= 1;
            compile(&load(&data), FIRST, &[6]);
        }

        // A length past the end is refused even where the checksum holds.
        let mut shaders = data[32..].to_vec();
        shaders[33] = 0xFF;
        let mut data = sha256(&shaders).unwrap().to_vec();
        data.append(&mut shaders);
        compile(&load(&data), FIRST, &[6]);
    }

    #[test]
    fn digest_covers_every_input() {
        let digest = |source: &str, entry_point: &str, stage, shader_model, options: &[u8]| {
            let key = ShaderCacheKey {
                source: source.to_owned(),
                entry_point: entry_point.to_owned(),
                stage,
                shader_model,
            };
            ShaderDigest::new(&key, options).unwrap()
        };
        let (vertex, fragment) = (naga::ShaderStage::Vertex, naga::ShaderStage::Fragment);
        let (v6_0, v6_6) = (ShaderModel::V6_0, ShaderModel::V6_6);
        let digests = [
            digest("ab", "c", vertex, v6_0, &[0]),
            digest("abc", "c", vertex, v6_0, &[0]),
            digest("ab", "d", vertex, v6_0, &[0]),
            digest("ab", "c", fragment, v6_0, &[0]),
            digest("ab", "c", vertex, v6_6, &[0]),
            digest("ab", "c", vertex, v6_0, &[1]),
            digest("b", "c", vertex, v6_0, &[0, b'a']),
        ];

        assert_eq!(digests[0], digest("ab", "c", vertex, v6_0, &[0]));
        for (index, digest) in digests.iter().enumerate() {
            assert!(!digests[..index].contains(digest));
        }
    }
}
