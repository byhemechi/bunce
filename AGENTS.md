# AGENTS.md

## Project Overview

`bunce` is a Rust library crate (`edition = "2024"`, zero required dependencies; optional `cranelift` feature for JIT compilation) for representing parser-combinator rule sets.

## Repository Layout

- `Cargo.toml` — Crate manifest (`bunce`, Rust 2024 edition, optional `cranelift` feature).
- `src/lib.rs` — Module declarations and public re-exports.
- `src/atom.rs` — Raw-byte (`BytePattern`) and Unicode (`UnicodePattern`) terminal atoms (`Atom`).
- `src/combinator.rs` — Combinator expressions (`Combinator<N>`) and `Node<N>` builders / `Display` formatting.
- `src/parser_set.rs` — `ParserSet<N>`, `ValidationError<N>`, grammar validation, and `compile_with`.
- `src/ebnf.rs` — W3C / Fluent-style EBNF parser (`ebnf::parse`, `ebnf::parse_with_entry`, `ebnf::compile`, `ebnf::compile_with_entry`, `EbnfError`, `EbnfCompileError`).
- `src/compiler.rs` — `Compiler<N>` trait for backend compilers that lower a `ParserSet<N>` into a `Program<N>`.
- `src/program.rs` — `Program<N>` trait for executable backend programs streaming `ProgramOutput<N>`.
- `src/output.rs` — `Location`, `Span`, `Event<N>`, and the fallible `ProgramOutput<N>` iterator trait.
- `src/tree.rs` — `Tree<N>`, `TreeNode<N>`, and `TreeError<N, E>` for materializing a parse tree from any `ProgramOutput<N>`.
- `src/interpreter.rs` — `InterpreterCompiler` and `Interpreter<N>` backtracking PEG backend, plus `InterpreterOutput<N>`, `CompileError<N>`, and `ParseError`.
- `src/jit.rs` — `JitCompiler` (`OptLevel`) and `JitProgram<N>` Cranelift JIT-compiled backend (gated behind `#[cfg(feature = "cranelift")]`), plus `JitOutput<N>` and `JitError<N>`.
- `tests/common/fluent.rs` — Shared 46-rule Fluent (FTL) EBNF grammar definition used by integration tests and benchmarks.
- `tests/fluent_ebnf.rs` — Integration test verifying the Fluent (FTL) EBNF grammar and parsing `tests/fluent_example.ftl` via `Interpreter` and `JitProgram`.
- `tests/fluent_example.ftl` — Example Fluent (FTL) input file used by tests and benchmarks.
- `benches/parsing.rs` — Criterion benchmarks comparing `Interpreter` and `JitProgram` on Fluent parsing, tree construction, and compilation.

## Core Architecture

- **Generic rule names (`N: Display + Hash`)**:
  - `ParserSet<N>`, `Node<N>`, `Combinator<N>`, `ValidationError<N>`, `Program<N>`, `Event<N>`, and `ProgramOutput<N>` require `N: Display + Hash`.
  - Lookup/mutation methods on `ParserSet<N>` and `PartialEq`/`Eq` additionally require `N: Eq`; `ParserSet::validate` requires `N: Eq + Clone`.
- **Dual-mode terminals (`Atom`)**:
  - `Atom::RawBytes(BytePattern)` — `Any`, `Byte(u8)`, `Bytes(Vec<u8>)`, `Range(RangeInclusive<u8>)`, `OneOf(Vec<u8>)`.
  - `Atom::Unicode(UnicodePattern)` — `Any`, `Char(char)`, `Str(String)`, `Range(RangeInclusive<char>)`, `OneOf(Vec<char>)`.
  - Raw-byte and Unicode terminals can be used independently or mixed within the same `ParserSet`.
- **Combinators (`Combinator<N>`)**:
  - `Empty`, `Eof`, `Atom`, `RuleRef`, `Sequence`, `Choice`, `Optional`, `ZeroOrMore`, `OneOrMore`, `Repeat { node, min, max }`, `And`, `Not`.
  - EBNF set differences (`A - B`) are represented as `Sequence([Not(B), A])`.
- **Output control (`Node<N>::exported`)**:
  - Every `Node<N>` carries `pub exported: bool` indicating whether its matched content is included in parse output.
  - Content/AST nodes default to `exported: true`; lookaheads (`Node::and`, `Node::not`) and silent builders (`Node::silent`, `.with_exported(false)`) set `exported: false`.
  - In `Display` output, non-exported nodes are prefixed with `~`.
- **Grammar validation (`ParserSet::validate`)**:
  - Checks that any configured `entry` rule exists, every `RuleRef` targets a defined rule, `Repeat` bounds satisfy `min <= max`, and byte/Unicode ranges are non-empty.

## Commands

- Run all unit and integration tests:
  ```sh
  cargo test
  ```
