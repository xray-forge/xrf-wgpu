/*!
Finding what each argument of a function is given, across all the calls to it.

A backend that can refer to a value where it lies, rather than copy it into the
function, may do so only if every call passes a value from the same place. What
a place is, and which values have one, is the backend's to say.
*/

use crate::{arena::Handle, valid, Block, Expression, FastHashMap, Function, Module, Statement};

/// The function or entry point an expression stands in.
#[derive(Clone, Copy)]
pub(super) struct Caller<'a> {
    pub module: &'a Module,
    pub function: &'a Function,
    #[cfg_attr(
        not(msl_out),
        expect(dead_code, reason = "only Metal's sources go by type")
    )]
    pub info: &'a valid::FunctionInfo,
    /// None in an entry point, whose arguments no call gives.
    pub handle: Option<Handle<Function>>,
}

/// The source of each function's arguments, where all its calls agree on one.
pub(super) struct ArgumentSources<S> {
    /// None where the calls disagree, or one passes a value without a source.
    sources: FastHashMap<(Handle<Function>, u32), Option<S>>,
}

impl<S> Default for ArgumentSources<S> {
    fn default() -> Self {
        Self {
            sources: FastHashMap::default(),
        }
    }
}

impl<S: Copy + PartialEq> ArgumentSources<S> {
    /// Reads every call in `module`. `find_source` gives the source of an expression's value in its caller, whose own
    /// arguments' sources are known by then.
    pub(super) fn new(
        module: &Module,
        info: &valid::ModuleInfo,
        find_source: impl Fn(&Self, Caller<'_>, Handle<Expression>) -> Option<S>,
    ) -> Self {
        let mut arguments = Self::default();

        for (index, entry_point) in module.entry_points.iter().enumerate() {
            let caller = Caller {
                module,
                function: &entry_point.function,
                info: info.get_entry_point(index),
                handle: None,
            };

            arguments.add_calls(caller, &caller.function.body, &find_source);
        }

        // A function stands after those it calls, so in reverse every call to it is read before its own calls are.
        for (handle, function) in module.functions.iter().rev() {
            let caller = Caller {
                module,
                function,
                info: &info[handle],
                handle: Some(handle),
            };

            arguments.add_calls(caller, &function.body, &find_source);
        }

        arguments
    }

    /// The source of the argument `index` of `function`.
    pub(super) fn get(&self, function: Handle<Function>, index: u32) -> Option<S> {
        self.sources.get(&(function, index)).copied().flatten()
    }

    fn add_calls(
        &mut self,
        caller: Caller<'_>,
        block: &Block,
        find_source: &impl Fn(&Self, Caller<'_>, Handle<Expression>) -> Option<S>,
    ) {
        for statement in block {
            match *statement {
                Statement::Call {
                    function: callee,
                    ref arguments,
                    ..
                } => {
                    for (index, &argument) in arguments.iter().enumerate() {
                        let source = find_source(self, caller, argument);

                        self.sources
                            .entry((callee, index as u32))
                            .and_modify(|known| {
                                if *known != source {
                                    *known = None;
                                }
                            })
                            .or_insert(source);
                    }
                }
                Statement::Block(ref block) => self.add_calls(caller, block, find_source),
                Statement::If {
                    ref accept,
                    ref reject,
                    ..
                } => {
                    self.add_calls(caller, accept, find_source);
                    self.add_calls(caller, reject, find_source);
                }
                Statement::Switch { ref cases, .. } => {
                    for case in cases {
                        self.add_calls(caller, &case.body, find_source);
                    }
                }
                Statement::Loop {
                    ref body,
                    ref continuing,
                    ..
                } => {
                    self.add_calls(caller, body, find_source);
                    self.add_calls(caller, continuing, find_source);
                }
                _ => {}
            }
        }
    }
}
