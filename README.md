# bunce

`bunce` is a Rust library (edition 2024) for defining parser-combinator grammars, compiling them through a backend `Compiler`, and executing the resulting `Program` over byte slices to stream parse events or construct a parse tree.

The crate has no required dependencies. An optional `cranelift` feature enables a Cranelift JIT-compiled backend.

## Core Types

- **`ParserSet<N>`** — A set of named rules with an optional entry rule and grammar validation (`ParserSet::validate`). Rule names `N` are generic (`Display + Hash`, plus `Eq`/`Clone` for lookups and validation).
- **`Node<N>` / `Combinator<N>`** — Combinator tree nodes (`Empty`, `Eof`, `Atom`, `RuleRef`, `Sequence`, `Choice`, `Optional`, `ZeroOrMore`, `OneOrMore`, `Repeat`, `And`, `Not`). Each `Node` has an `exported: bool` flag controlling whether its matched content emits events.
- **`Atom`** — Terminal patterns matching either raw bytes (`Atom::RawBytes(BytePattern)`) or UTF-8 Unicode scalar values (`Atom::Unicode(UnicodePattern)`). Both modes can be mixed in the same `ParserSet`.
- **`Compiler<N>`** — Trait for lowering a `ParserSet<N>` into a `Program<N>`.
  - `InterpreterCompiler` — Compiles a `ParserSet<N>` into an `Interpreter<N>` backtracking PEG interpreter.
  - `JitCompiler` (requires `cranelift` feature) — Compiles a `ParserSet<N>` into a `JitProgram<N>` using Cranelift. Supports `OptLevel::None`, `OptLevel::Speed` (default), and `OptLevel::SpeedAndSize`.
- **`Program<N>`** — Trait for executing a compiled grammar on `&[u8]` via `run`, returning a `ProgramOutput<N>`.
- **`ProgramOutput<N>` / `Event<N>` / `Span`** — Fallible iterator yielding `Result<Event<N>, Error>` with `Event::Enter { rule, location }`, `Event::Exit { rule, span }`, and `Event::Token { span }`. `Location` is a byte offset (`usize`) and `Span` is a half-open byte range `[start, end)`.
- **`Tree<N>` / `TreeNode<N>`** — Parse tree constructed from any `ProgramOutput<N>` via `Tree::from_output` or `ProgramOutput::into_tree`.
- **`ebnf`** — Parser for W3C EBNF grammars (`ebnf::parse`, `ebnf::parse_with_entry`, `ebnf::compile`, `ebnf::compile_with_entry`).

## Usage

### Building a Grammar Programmatically

```rust
use bunce::{
    BytePattern, Compiler, InterpreterCompiler, Node, ParserSet, Program, ProgramOutput,
    UnicodePattern,
};

let mut grammar = ParserSet::with_entry("packet");

// Silent raw-byte header (matched, but omitted from output events)
grammar.add_rule(
    "magic",
    Node::raw_bytes(BytePattern::Bytes(vec![0x89, 0x50])).with_exported(false),
);

// Exported Unicode identifier
grammar.add_rule(
    "tag",
    Node::one_or_more(Node::unicode(UnicodePattern::Range('a'..='z'))),
);

grammar.add_rule(
    "packet",
    Node::sequence(vec![
        Node::rule_ref("magic").with_exported(false),
        Node::unicode(UnicodePattern::Char(':')).with_exported(false),
        Node::rule_ref("tag"),
        Node::eof().with_exported(false),
    ]),
);

let program = InterpreterCompiler.compile(grammar).unwrap();

// Stream events directly
let input = b"\x89P:hello";
let events: Vec<_> = program.run(input).collect::<Result<_, _>>().unwrap();

// Or materialize a parse tree
let tree = program.run(input).into_tree().unwrap();
let root = tree.root().unwrap();
assert_eq!(root.children()[0].slice_bytes(input), Some(&b"hello"[..]));
```

You can also call `grammar.compile_with(&InterpreterCompiler)` instead of `InterpreterCompiler.compile(grammar)`.

### Compiling from EBNF

The `ebnf` module parses W3C EBNF grammars into `ParserSet<String>` (with the first defined rule as the default entry) or compiles them directly with any `Compiler<String>`:

```rust
use bunce::{InterpreterCompiler, Program, ProgramOutput, ebnf};

let grammar = r#"
    Pair ::= Ident ~"=" Number EOF
    Ident ::= [a-zA-Z_][a-zA-Z0-9_]*
    Number ::= [0-9]+
"#;

let program = ebnf::compile(grammar, &InterpreterCompiler).unwrap();
let input = "count=42";
let tree = program.run(input.as_bytes()).into_tree().unwrap();

let root = tree.root().unwrap();
assert_eq!(root.children()[0].slice_str(input), Some("count"));
assert_eq!(root.children()[1].slice_str(input), Some("42"));
```

Supported EBNF constructs:

- Rule definitions: `Name ::= expr` or `Name := expr`, optional trailing `;`, optional `~Name` prefix to mark the rule silent.
- Operators: `|` choice, concatenation, `A - B` set difference, `?` / `*` / `+` / `{n}` / `{n,}` / `{n,m}` quantifiers, `(...)` grouping.
- Prefixes: `~expr` (silent / `exported: false`), `&expr` (positive lookahead), `!expr` (negative lookahead).
- Terminals: `"..."` and `'...'` string literals (with `\n`, `\r`, `\t`, `\xHH`, `\uHHHH`, `\u{...}`, `\UHHHHHHHH` escapes), `[...]` and `[^...]` character classes, `/.../` regex literals, `#xHHHH` hex character literals, `.` (any char), `EOF`, `ε` / `EMPTY`.
- Comments: `// ...`, `/* ... */`, and `(* ... *)`.

Use `ebnf::parse_with_entry` or `ebnf::compile_with_entry` to override the default entry rule.

### Using the Cranelift JIT Backend

Enable the `cranelift` feature in `Cargo.toml`:

```toml
[dependencies]
bunce = { path = ".", features = ["cranelift"] }
```

Compile with `JitCompiler`:

```rust
use bunce::{Compiler, JitCompiler, OptLevel, Program, ProgramOutput, ebnf};

let compiler = JitCompiler::new().with_opt_level(OptLevel::Speed);
let program = ebnf::compile("Word ::= [a-z]+ EOF", &compiler).unwrap();
let tree = program.run(b"hello").into_tree().unwrap();
```

## Features

- `default` — Core library, `ebnf` parser, `Tree`, and `InterpreterCompiler` / `Interpreter` (no dependencies).
- `cranelift` — Adds `JitCompiler`, `OptLevel`, `JitProgram`, `JitOutput`, and `JitError`.

## Testing and Benchmarking

Run the default test suite:

```sh
cargo test
```

Run tests including the Cranelift JIT backend:

```sh
cargo test --features cranelift
```

Run Criterion benchmarks:

```sh
cargo bench --bench parsing --features cranelift
```
