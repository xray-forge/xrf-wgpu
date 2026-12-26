+++
category = "changes"
area = "dx12"
+++

`@builtin(vertex_index)` and `@builtin(instance_index)` now include an indirect draw's first vertex and instance with `InstanceFlags::VALIDATION_INDIRECT_CALL` disabled, read from shader model 6.8's extended command info. Devices without it validate indirect calls even where the flag is disabled.
