use wgpu::{
    util::DeviceExt, AccelerationStructureFlags, AccelerationStructureUpdateMode, BindGroup,
    BindGroupDescriptor, BindGroupEntry, Blas, Buffer, BufferDescriptor, BufferUsages,
    CommandEncoder, CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline,
    ComputePipelineDescriptor, CreateTlasDescriptor, Features, PipelineCompilationOptions,
    PollType, Tlas, TlasInstance,
};
use wgpu_test::{
    apply, fail, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

use super::{acceleration_structure_limits, AsBuildContext, Z_TRIANGLE};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(TLAS_REBUILT_WITH_CHANGED_INSTANCES);
    tests.push(TLAS_USED_AFTER_ITS_BLAS_IS_REBUILT);
}

#[apply(gpu_test!)]
static TLAS_REBUILT_WITH_CHANGED_INSTANCES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(acceleration_structure_limits())
            .features(Features::EXPERIMENTAL_RAY_QUERY),
    )
    .run_sync(tlas_rebuilt_with_changed_instances);

#[apply(gpu_test!)]
static TLAS_USED_AFTER_ITS_BLAS_IS_REBUILT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(acceleration_structure_limits())
            .features(Features::EXPERIMENTAL_RAY_QUERY),
    )
    .run_sync(tlas_used_after_its_blas_is_rebuilt);

/// Traces one ray at each of the four places an instance may stand, and writes the custom data and
/// the index of the one it hits, or `MISS` for both.
const SHADER: &str = "
enable wgpu_ray_query;

@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> hits: array<vec2<u32>, 4>;

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var query: ray_query;

    rayQueryInitialize(
        &query,
        scene,
        RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.0, 10.0, vec3<f32>(f32(id.x) * 10.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)),
    );
    while rayQueryProceed(&query) {}

    let hit = rayQueryGetCommittedIntersection(&query);

    if hit.kind == RAY_QUERY_INTERSECTION_NONE {
        hits[id.x] = vec2<u32>(0xFFFFFFFFu);
    } else {
        hits[id.x] = vec2<u32>(hit.instance_custom_data, hit.instance_index);
    }
}
";

const MISS: [u32; 2] = [u32::MAX; 2];

/// An instance of `blas` that stands at `place`, one of the four the shader looks at.
fn instance(blas: &Blas, place: u8, custom_data: u32) -> Option<TlasInstance> {
    let mut transform = [0.0; 12];

    transform[0] = 1.0;
    transform[5] = 1.0;
    transform[10] = 1.0;
    transform[3] = f32::from(place) * 10.0;

    Some(TlasInstance::new(
        blas,
        transform,
        custom_data,
        0xFF,
        0,
        wgpu::AccelerationStructureInstanceFlags::empty(),
    ))
}

fn create_tlas(ctx: &TestingContext) -> Tlas {
    ctx.device.create_tlas(&CreateTlasDescriptor {
        label: Some("rebuilt TLAS"),
        max_instances: 4,
        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: AccelerationStructureUpdateMode::Build,
    })
}

fn create_pipeline(ctx: &TestingContext) -> ComputePipeline {
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

    ctx.device
        .create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        })
}

fn create_hits(ctx: &TestingContext) -> Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hits"),
            contents: &[0; 32],
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        })
}

fn bind(ctx: &TestingContext, pipeline: &ComputePipeline, tlas: &Tlas, hits: &Buffer) -> BindGroup {
    ctx.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: tlas.as_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: hits.as_entire_binding(),
            },
        ],
    })
}

fn dispatch(encoder: &mut CommandEncoder, pipeline: &ComputePipeline, group: &BindGroup) {
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());

    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(1, 1, 1);
}

/// Returns what a ray at each place hits in `tlas`, as last built.
fn trace(ctx: &TestingContext, pipeline: &ComputePipeline, tlas: &Tlas) -> Vec<[u32; 2]> {
    let hits = create_hits(ctx);
    let readback = ctx.device.create_buffer(&BufferDescriptor {
        label: Some("hits readback"),
        size: hits.size(),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let group = bind(ctx, pipeline, tlas, &hits);
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());

    // Two passes, since each binds the TLAS anew.
    for _ in 0..2 {
        dispatch(&mut encoder, pipeline, &group);
    }

    encoder.copy_buffer_to_buffer(&hits, 0, &readback, 0, hits.size());
    ctx.queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();

    let mapped = readback.get_mapped_range(..).unwrap();

    bytemuck::cast_slice(&mapped).to_vec()
}

/// A TLAS built again holds exactly the instances it has at that build: those moved, removed,
/// replaced and added since the last one, and those left alone.
fn tlas_rebuilt_with_changed_instances(ctx: TestingContext) {
    let empty = AccelerationStructureFlags::empty();
    let first = AsBuildContext::with_vertices(&ctx, Z_TRIANGLE, empty, empty);
    let second = AsBuildContext::with_vertices(&ctx, Z_TRIANGLE, empty, empty);
    let mut tlas = create_tlas(&ctx);
    let pipeline = create_pipeline(&ctx);
    let build = |tlas: &Tlas| {
        let mut encoder = ctx
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());

        encoder.build_acceleration_structures([], [tlas]);
        ctx.queue.submit([encoder.finish()]);
    };
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());

    encoder
        .build_acceleration_structures([&first.blas_build_entry(), &second.blas_build_entry()], []);
    ctx.queue.submit([encoder.finish()]);

    tlas[0] = instance(&first.blas, 0, 1);
    tlas[1] = instance(&first.blas, 1, 2);
    tlas[2] = instance(&second.blas, 2, 3);
    build(&tlas);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [[1, 0], [2, 1], [3, 2], MISS],
        "built first"
    );

    tlas[1] = instance(&first.blas, 3, 2);
    build(&tlas);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [[1, 0], MISS, [3, 2], [2, 1]],
        "one moved"
    );

    tlas[0] = None;
    build(&tlas);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [MISS, MISS, [3, 1], [2, 0]],
        "the first removed, so the others move up"
    );

    // The last instance of the second structure goes, and the first structure's come back.
    tlas[0] = instance(&first.blas, 0, 4);
    tlas[2] = None;
    tlas[3] = instance(&first.blas, 1, 5);
    build(&tlas);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [[4, 0], [5, 2], MISS, [2, 1]],
        "one structure left unused"
    );

    // Two builds of one encoder each keep their own instances until it is submitted.
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());

    tlas[1] = instance(&second.blas, 2, 6);
    encoder.build_acceleration_structures([], [&tlas]);
    tlas[1] = instance(&second.blas, 3, 7);
    encoder.build_acceleration_structures([], [&tlas]);
    ctx.queue.submit([encoder.finish()]);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [[4, 0], [5, 2], MISS, [7, 1]],
        "the later build of one encoder holds"
    );

    // A clone shares the structure, but not the instances.
    let mut clone = tlas.clone();

    clone[0] = instance(&first.blas, 2, 8);
    build(&clone);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [MISS, [5, 2], [8, 0], [7, 1]],
        "built from the clone"
    );
    build(&tlas);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [[4, 0], [5, 2], MISS, [7, 1]],
        "built from the first again"
    );

    // A build refused for one instance is refused again until that instance is right, and then takes
    // up every other change made meanwhile.
    tlas[0] = instance(&first.blas, 2, 9);
    tlas[1] = instance(&second.blas, 3, 1 << 24);

    for _ in 0..2 {
        fail(&ctx.device, || build(&tlas), Some("custom data"));
    }

    tlas[1] = instance(&second.blas, 0, 10);
    build(&tlas);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [[10, 1], [5, 2], [9, 0], MISS],
        "built after a refused build"
    );

    // A refused build may leave its instances holding the last reference to their structure, which
    // the next build then lets go of.
    let third = AsBuildContext::with_vertices(&ctx, Z_TRIANGLE, empty, empty);

    tlas[0] = instance(&third.blas, 2, 11);
    tlas[1] = instance(&second.blas, 0, 1 << 24);
    fail(&ctx.device, || build(&tlas), Some("custom data"));
    tlas[0] = instance(&first.blas, 2, 9);
    tlas[1] = instance(&second.blas, 0, 10);
    drop(third);
    build(&tlas);
    assert_eq!(
        trace(&ctx, &pipeline, &tlas),
        [[10, 1], [5, 2], [9, 0], MISS],
        "built after the refused build's structure was dropped"
    );

    for index in 0..4 {
        tlas[index] = None;
    }

    build(&tlas);
    assert_eq!(trace(&ctx, &pipeline, &tlas), [MISS; 4], "all removed");
}

/// A TLAS found valid for one pass is checked again for a later pass of the same encoder, once its
/// BLAS was built anew between them.
fn tlas_used_after_its_blas_is_rebuilt(ctx: TestingContext) {
    let empty = AccelerationStructureFlags::empty();
    let built = AsBuildContext::with_vertices(&ctx, Z_TRIANGLE, empty, empty);
    let pipeline = create_pipeline(&ctx);
    let mut tlas = create_tlas(&ctx);

    tlas[0] = instance(&built.blas, 0, 1);

    let group = bind(&ctx, &pipeline, &tlas, &create_hits(&ctx));
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());

    encoder.build_acceleration_structures([&built.blas_build_entry()], [&tlas]);
    dispatch(&mut encoder, &pipeline, &group);
    encoder.build_acceleration_structures([&built.blas_build_entry()], []);
    dispatch(&mut encoder, &pipeline, &group);
    fail(
        &ctx.device,
        || ctx.queue.submit([encoder.finish()]),
        Some("newer"),
    );
}
