#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod atom;
pub mod combinator;
pub mod compiler;
pub mod ebnf;
pub mod interpreter;
#[cfg(feature = "cranelift")]
pub mod jit;
pub mod output;
pub mod parser_set;
pub mod program;
pub mod tree;

pub use atom::{Atom, ByteClass, BytePattern, ByteRange, UnicodeClass, UnicodePattern, UnicodeRange};
pub use combinator::{Combinator, Node};
pub use compiler::Compiler;
pub use ebnf::{EbnfCompileError, EbnfError};
pub use interpreter::{
    CompileError, Interpreter, InterpreterCompiler, InterpreterOutput, ParseError,
};
#[cfg(feature = "cranelift")]
pub use jit::{JitCompiler, JitError, JitOutput, JitProgram, OptLevel};
pub use output::{Event, Location, ProgramOutput, Span};
pub use parser_set::{ParserSet, ValidationError};
pub use program::Program;
pub use tree::{Tree, TreeError, TreeNode};
