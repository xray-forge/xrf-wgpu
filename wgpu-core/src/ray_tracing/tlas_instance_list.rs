use alloc::{sync::Arc, vec::Vec};

use wgt::{AccelerationStructureFlags, AccelerationStructureInstanceFlags};

use super::{ArcTlasInstance, BuildAccelerationStructureError, TlasInstance};
use crate::{
    device::Device,
    ray_tracing_pipeline::RayTracingIntersectionType,
    resource::{Blas, Labeled as _, Tlas, TlasIntersectionType, Trackable as _},
    track::TrackerIndex,
    FastHashMap,
};

/// The filled instances of a [`Tlas`], also packed as the backend reads them.
///
/// Each [`Tlas`] keeps the list it was last built from. The next build compares its instances with
/// that list, and validates and packs only those that differ.
#[derive(Debug, Clone, Default)]
pub struct TlasInstanceList {
    instances: Vec<ArcTlasInstance>,
    /// `instances` packed by the backend, one after another.
    bytes: Vec<u8>,
    /// Each [`Blas`] in `instances`, and how many of them refer to it.
    blas_uses: FastHashMap<TrackerIndex, (Arc<Blas>, usize)>,
    /// Each intersection type in `instances`, and how many of them have it.
    intersection_uses: FastHashMap<TlasIntersectionType, usize>,
    /// The structures in `blas_uses`, or `None` once that set has changed.
    dependencies: Option<Arc<Vec<Arc<Blas>>>>,
}

impl TlasInstanceList {
    /// Makes this the list of `instances`, which are to be built into `tlas`.
    ///
    /// After an error the list holds a mix of its earlier and the new instances, all of them valid,
    /// so the next call reports the same error unless the instance at fault has changed.
    pub(crate) fn update<'a>(
        &mut self,
        tlas: &Tlas,
        instances: impl Iterator<Item = Option<TlasInstance<'a>>>,
    ) -> Result<(), BuildAccelerationStructureError> {
        profiling::scope!("TlasInstanceList::update");

        let mut count = 0;

        for (instance_idx, instance) in instances.enumerate() {
            let Some(instance) = instance else {
                continue;
            };

            if !self
                .instances
                .get(count)
                .is_some_and(|held| instance.is_same(held))
            {
                let intersection_type = Self::validate(tlas, instance_idx, &instance)?;
                self.put(&tlas.device, count, &instance, intersection_type);
            }

            count += 1;
        }

        self.truncate(&tlas.device, count);
        self.dependencies.get_or_insert_with(|| {
            Arc::new(
                self.blas_uses
                    .values()
                    .map(|(blas, _)| blas.clone())
                    .collect(),
            )
        });

        Ok(())
    }

    pub(crate) fn instances(&self) -> &[ArcTlasInstance] {
        &self.instances
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns every [`Blas`] the instances refer to, once each.
    pub(crate) fn dependencies(&self) -> Arc<Vec<Arc<Blas>>> {
        self.dependencies.clone().unwrap_or_default()
    }

    pub(crate) fn intersection_types(&self) -> impl Iterator<Item = TlasIntersectionType> + '_ {
        self.intersection_uses.keys().copied()
    }

    /// Checks that `instance` may be built into `tlas`, and returns its intersection type.
    fn validate(
        tlas: &Tlas,
        instance_idx: usize,
        instance: &TlasInstance<'_>,
    ) -> Result<TlasIntersectionType, BuildAccelerationStructureError> {
        let blas = instance.blas;

        blas.check_is_valid()?;

        if instance.custom_data >= (1u32 << 24u32) {
            return Err(BuildAccelerationStructureError::TlasInvalidCustomData(
                tlas.error_ident(),
                instance_idx,
            ));
        }

        if instance.flags.contains(
            AccelerationStructureInstanceFlags::FORCE_NO_OPAQUE
                | AccelerationStructureInstanceFlags::FORCE_OPAQUE,
        ) {
            return Err(BuildAccelerationStructureError::TlasInstanceFlagsInvalid(
                instance.flags,
            ));
        }

        if instance.intersection_index >= (1u32 << 24u32) {
            return Err(
                BuildAccelerationStructureError::TlasInvalidIntersectionIndex(
                    tlas.error_ident(),
                    instance_idx,
                    instance.intersection_index,
                ),
            );
        } else if instance.intersection_index != 0 {
            tlas.device
                .require_features(wgt::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES)?;
        }

        let vertex_return = AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN;

        if tlas.flags.contains(vertex_return) && !blas.flags.contains(vertex_return) {
            return Err(
                BuildAccelerationStructureError::TlasDependentMissingVertexReturn(
                    tlas.error_ident(),
                    blas.error_ident(),
                ),
            );
        }

        Ok(Self::intersection_type(blas, instance.intersection_index))
    }

    fn intersection_type(blas: &Blas, index: u32) -> TlasIntersectionType {
        TlasIntersectionType {
            index,
            required_intersection_ty: match blas.sizes {
                wgt::BlasGeometrySizeDescriptors::Triangles { .. } => {
                    RayTracingIntersectionType::Triangle
                }
                wgt::BlasGeometrySizeDescriptors::AABBs { .. } => RayTracingIntersectionType::AABB,
            },
        }
    }

    /// Puts `instance` at `position`, in place of the one there or behind the last.
    fn put(
        &mut self,
        device: &Device,
        position: usize,
        instance: &TlasInstance<'_>,
        intersection_type: TlasIntersectionType,
    ) {
        let end = self.bytes.len();

        device.raw().tlas_instance_to_bytes(
            hal::TlasInstance {
                transform: *instance.transform,
                custom_data: instance.custom_data,
                mask: instance.mask,
                blas_address: instance.blas.handle,
                pipeline_intersection_data_offset: instance.intersection_index,
                flags: instance.flags,
            },
            &mut self.bytes,
        );

        // The new instance is counted before the one it replaces is forgotten, since they often
        // refer to the same structure.
        self.blas_uses
            .entry(instance.blas.tracker_index())
            .or_insert_with(|| {
                self.dependencies = None;
                (instance.blas.clone(), 0)
            })
            .1 += 1;
        *self.intersection_uses.entry(intersection_type).or_insert(0) += 1;

        let instance = instance.to_arc();

        if let Some(held) = self.instances.get_mut(position) {
            let replaced = core::mem::replace(held, instance);

            self.bytes
                .copy_within(end.., position * Self::instance_size(device));
            self.bytes.truncate(end);
            self.forget(&replaced);
        } else {
            self.instances.push(instance);
        }
    }

    /// Keeps only the first `count` instances.
    fn truncate(&mut self, device: &Device, count: usize) {
        while self.instances.len() > count {
            if let Some(removed) = self.instances.pop() {
                self.forget(&removed);
            }
        }

        self.bytes.truncate(count * Self::instance_size(device));
    }

    /// Takes an instance that is no longer in the list out of the counts.
    fn forget(&mut self, instance: &ArcTlasInstance) {
        let blas = instance.blas.tracker_index();
        let intersection_type =
            Self::intersection_type(&instance.blas, instance.intersection_index);

        if let Some((_, uses)) = self.blas_uses.get_mut(&blas) {
            *uses -= 1;

            if *uses == 0 {
                self.blas_uses.remove(&blas);
                self.dependencies = None;
            }
        }

        if let Some(uses) = self.intersection_uses.get_mut(&intersection_type) {
            *uses -= 1;

            if *uses == 0 {
                self.intersection_uses.remove(&intersection_type);
            }
        }
    }

    fn instance_size(device: &Device) -> usize {
        device.alignments.raw_tlas_instance_size as usize
    }
}
