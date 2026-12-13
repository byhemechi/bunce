# AGENTS.md

## Project Overview

`bunce` is a Rust library crate (`edition = "2024"`, zero external dependencies) for representing parser-combinator rule sets.

## Repository Layout

- `Cargo.toml` — Crate manifest (`bunce`, Rust 2024 edition).
- `src/lib.rs` — Core parser-combinator set data structures, `Display` implementations, builders, validation, and unit tests.
- `tests/fluent_ebnf.rs` — Integration test modeling the full 46-rule Fluent (FTL) EBNF grammar using `ParserSet<FluentRule>`.

## Core Architecture (`src/lib.rs`)

- **Generic rule names (`N: Display + Hash`)**:
  - `ParserSet<N>`, `Node<N>`, `Combinator<N>`, and `ValidationError<N>` require `N: Display + Hash`.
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
