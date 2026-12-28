/*!
Finding values the generated code can index where they lie, rather than copy.

SPIR-V can index an array by a value known only at run time only through a
pointer. To index one inside a value, such as a uniform passed to a function,
the writer copies the whole value to a variable of the function first, and a
driver keeps that copy in memory. For a uniform of a few hundred bytes, read by
every vertex or pixel, the copies can cost more than everything else the shader
does.

Nothing writes uniforms or read-only storage buffers while a shader runs, so
the value loaded from one can be indexed there instead. A function can't take a
pointer to them, but it can name the global variable itself, so an argument is
indexed there only if all its calls pass the whole of the same one.
*/

use crate::{
    arena::Handle,
    back::argument_sources::{ArgumentSources, Caller},
    valid, AddressSpace, Expression, GlobalVariable, Module, StorageAccess,
};

/// The global variable each function argument always holds the value of.
pub(super) type ReadOnlyArguments = ArgumentSources<Handle<GlobalVariable>>;

/// Whether nothing writes the memory of `space` while a shader runs.
pub(super) const fn is_read_only(space: AddressSpace) -> bool {
    match space {
        AddressSpace::Uniform => true,
        AddressSpace::Storage { access } => !access.contains(StorageAccess::STORE),
        _ => false,
    }
}

pub(super) fn find_read_only_arguments(
    module: &Module,
    info: &valid::ModuleInfo,
) -> ReadOnlyArguments {
    ArgumentSources::new(module, info, find_global)
}

/// The global variable `expression` is the whole value of.
fn find_global(
    arguments: &ReadOnlyArguments,
    caller: Caller<'_>,
    expression: Handle<Expression>,
) -> Option<Handle<GlobalVariable>> {
    match caller.function.expressions[expression] {
        Expression::Load { pointer } => match caller.function.expressions[pointer] {
            Expression::GlobalVariable(global)
                if is_read_only(caller.module.global_variables[global].space) =>
            {
                Some(global)
            }
            _ => None,
        },
        Expression::FunctionArgument(index) => arguments.get(caller.handle?, index),
        _ => None,
    }
}
