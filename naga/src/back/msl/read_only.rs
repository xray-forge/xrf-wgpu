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
    proc::index::{BoundsCheckPolicies, BoundsCheckPolicy},
    valid, AddressSpace, Block, Expression, FastHashMap, Function, Module, Statement,
    StorageAccess, TypeInner,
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
    /// The space each called function's argument takes, none where its calls disagree or one passes a copy.
    spaces: FastHashMap<(Handle<Function>, u32), Option<ReadOnlySpace>>,
    /// Whether an access out of bounds reads zero, which leaves a load no place to refer to.
    is_zeroing: bool,
}

impl ReadOnlyArguments {
    pub(super) fn new(
        module: &Module,
        info: &valid::ModuleInfo,
        policies: BoundsCheckPolicies,
    ) -> Self {
        let mut arguments = Self {
            is_zeroing: policies.contains(BoundsCheckPolicy::ReadZeroSkipWrite),
            ..Self::default()
        };

        for (index, entry_point) in module.entry_points.iter().enumerate() {
            let function = &entry_point.function;

            arguments.add_calls(
                module,
                function,
                info.get_entry_point(index),
                None,
                &function.body,
            );
        }

        // A function stands after those it calls, so in reverse every call to it is read before its own calls are.
        for (handle, function) in module.functions.iter().rev() {
            arguments.add_calls(
                module,
                function,
                &info[handle],
                Some(handle),
                &function.body,
            );
        }

        arguments
    }

    /// The space of the argument `index` of `function`, where it is declared as a reference.
    pub(super) fn get(&self, function: Handle<Function>, index: u32) -> Option<ReadOnlySpace> {
        self.spaces.get(&(function, index)).copied().flatten()
    }

    /// The space the value of `expression` lies in, where the generated code refers to it there. `origin` is none in an
    /// entry point.
    pub(super) fn find_space(
        &self,
        module: &Module,
        function: &Function,
        info: &valid::FunctionInfo,
        origin: Option<Handle<Function>>,
        expression: Handle<Expression>,
    ) -> Option<ReadOnlySpace> {
        let resolve = |handle: Handle<Expression>| info[handle].ty.inner_with(&module.types);

        if self.is_zeroing
            || !matches!(
                *resolve(expression),
                TypeInner::Struct { .. } | TypeInner::Array { .. }
            )
        {
            return None;
        }

        match function.expressions[expression] {
            Expression::Load { pointer } => ReadOnlySpace::new(resolve(pointer).pointer_space()?),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                self.find_space(module, function, info, origin, base)
            }
            Expression::FunctionArgument(index) => self.get(origin?, index),
            _ => None,
        }
    }

    fn add_calls(
        &mut self,
        module: &Module,
        function: &Function,
        info: &valid::FunctionInfo,
        origin: Option<Handle<Function>>,
        block: &Block,
    ) {
        for statement in block {
            match *statement {
                Statement::Call {
                    function: callee,
                    ref arguments,
                    ..
                } => {
                    for (index, &argument) in arguments.iter().enumerate() {
                        let space = self.find_space(module, function, info, origin, argument);

                        self.spaces
                            .entry((callee, index as u32))
                            .and_modify(|known| {
                                if *known != space {
                                    *known = None;
                                }
                            })
                            .or_insert(space);
                    }
                }
                Statement::Block(ref block) => {
                    self.add_calls(module, function, info, origin, block)
                }
                Statement::If {
                    ref accept,
                    ref reject,
                    ..
                } => {
                    self.add_calls(module, function, info, origin, accept);
                    self.add_calls(module, function, info, origin, reject);
                }
                Statement::Switch { ref cases, .. } => {
                    for case in cases {
                        self.add_calls(module, function, info, origin, &case.body);
                    }
                }
                Statement::Loop {
                    ref body,
                    ref continuing,
                    ..
                } => {
                    self.add_calls(module, function, info, origin, body);
                    self.add_calls(module, function, info, origin, continuing);
                }
                _ => {}
            }
        }
    }
}
