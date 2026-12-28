/*!
Finding values the generated code can refer to where they lie, rather than copy.

WGSL passes structs and arrays by value, and loading one reads all of it. If we
write that out literally, a function that takes a uniform as an argument copies
it whole at every call:

```ignore
Lights _e5 = lights;
float _e7 = attenuation(_e5, i);
```

Metal keeps such a copy in thread memory whenever it can't see through it, for
example when the function indexes an array inside it by a runtime value. For a
uniform of a few hundred bytes, read by every vertex or pixel, the copies can
cost more than everything else the shader does.

Nothing writes uniforms, immediates or read-only storage buffers while a shader
runs, so a reference to a value there stands for the value wherever it is used:

```ignore
constant Lights& _e5 = lights;
float _e7 = attenuation(_e5, i);
```

An argument's declaration has to name the address space it refers to, so a
function takes a reference only if all its calls pass a value from the same one.
*/

use core::fmt::{Display, Formatter, Result as FmtResult};

use crate::{
    arena::Handle,
    back::argument_sources::{ArgumentSources, Caller},
    proc::index::{BoundsCheckPolicies, BoundsCheckPolicy},
    valid, AddressSpace, Expression, Function, Module, StorageAccess, TypeInner,
};

/// The memory a reference in place of a value points into, displayed as the qualifiers it is declared with.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReadOnlySpace {
    Constant,
    Device,
}

impl ReadOnlySpace {
    const fn new(space: AddressSpace) -> Option<Self> {
        match space {
            AddressSpace::Uniform | AddressSpace::Immediate => Some(Self::Constant),
            AddressSpace::Storage { access } if !access.contains(StorageAccess::STORE) => {
                Some(Self::Device)
            }
            _ => None,
        }
    }
}

impl Display for ReadOnlySpace {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.write_str(match *self {
            Self::Constant => "constant",
            Self::Device => "const device",
        })
    }
}

/// The function arguments declared as references: those every call passes a value of one read-only space.
#[derive(Default)]
pub(super) struct ReadOnlyArguments {
    spaces: ArgumentSources<ReadOnlySpace>,
    /// Whether an access out of bounds reads zero, which leaves a load no place to refer to.
    is_zeroing: bool,
}

impl ReadOnlyArguments {
    pub(super) fn new(
        module: &Module,
        info: &valid::ModuleInfo,
        policies: BoundsCheckPolicies,
    ) -> Self {
        let is_zeroing = policies.contains(BoundsCheckPolicy::ReadZeroSkipWrite);

        if is_zeroing {
            return Self {
                is_zeroing,
                ..Self::default()
            };
        }

        Self {
            spaces: ArgumentSources::new(module, info, find_space),
            is_zeroing,
        }
    }

    /// The space of the argument `index` of `function`, where it is declared as a reference.
    pub(super) fn get(&self, function: Handle<Function>, index: u32) -> Option<ReadOnlySpace> {
        self.spaces.get(function, index)
    }

    /// The space the value of `expression` lies in, where the generated code refers to it there.
    pub(super) fn find_space(
        &self,
        caller: Caller<'_>,
        expression: Handle<Expression>,
    ) -> Option<ReadOnlySpace> {
        if self.is_zeroing {
            return None;
        }

        find_space(&self.spaces, caller, expression)
    }
}

fn find_space(
    spaces: &ArgumentSources<ReadOnlySpace>,
    caller: Caller<'_>,
    expression: Handle<Expression>,
) -> Option<ReadOnlySpace> {
    let resolve =
        |handle: Handle<Expression>| caller.info[handle].ty.inner_with(&caller.module.types);

    if !matches!(
        *resolve(expression),
        TypeInner::Struct { .. } | TypeInner::Array { .. }
    ) {
        return None;
    }

    match caller.function.expressions[expression] {
        Expression::Load { pointer } => ReadOnlySpace::new(resolve(pointer).pointer_space()?),
        Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
            find_space(spaces, caller, base)
        }
        Expression::FunctionArgument(index) => spaces.get(caller.handle?, index),
        _ => None,
    }
}
