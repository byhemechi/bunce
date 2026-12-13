#[path = "common/fluent.rs"]
mod fluent;

use bunce::{
    Atom, Combinator, Event, Interpreter, Program, ProgramOutput, Span, Tree, UnicodePattern,
};
use fluent::{FluentRule, build_fluent_parser_set};

#[test]
fn fluent_ebnf_tree_is_complete_and_valid() {
    let set = build_fluent_parser_set();

    assert_eq!(set.len(), 46);
    assert_eq!(set.entry(), Some(&FluentRule::Resource));
    assert_eq!(set.validate(), Ok(()));
}

#[test]
fn fluent_ebnf_exported_flags_distinguish_content_from_whitespace_and_delimiters() {
    let set = build_fluent_parser_set();

    // Whitespace rules are silent (not exported).
    for ws in [
        FluentRule::BlankInline,
        FluentRule::LineEnd,
        FluentRule::BlankBlock,
        FluentRule::Blank,
    ] {
        assert!(
            !set.get_rule(&ws).unwrap().exported,
            "expected {ws} to be silent"
        );
    }

    // AST-bearing rules are exported.
    for ast_rule in [
        FluentRule::Resource,
        FluentRule::Message,
        FluentRule::Term,
        FluentRule::CommentLine,
        FluentRule::Junk,
        FluentRule::Pattern,
        FluentRule::Identifier,
        FluentRule::StringLiteral,
        FluentRule::NumberLiteral,
        FluentRule::SelectExpression,
    ] {
        assert!(
            set.get_rule(&ast_rule).unwrap().exported,
            "expected {ast_rule} to be exported"
        );
    }

    // StringLiteral suppresses surrounding quotes while exporting inner quoted_char*.
    let string_lit = set.get_rule(&FluentRule::StringLiteral).unwrap();
    match &string_lit.kind {
        Combinator::Sequence(children) => {
            assert_eq!(children.len(), 3);
            assert!(!children[0].exported);
            assert!(children[1].exported);
            assert!(!children[2].exported);
        }
        other => panic!("expected Sequence for StringLiteral, got {other:?}"),
    }
}

#[test]
fn fluent_ebnf_unicode_escape_and_any_char_use_unicode_atoms() {
    let set = build_fluent_parser_set();

    let any_char = set.get_rule(&FluentRule::AnyChar).unwrap();
    assert_eq!(
        any_char.kind,
        Combinator::Atom(Atom::Unicode(UnicodePattern::Range('\u{0}'..='\u{10FFFF}')))
    );

    let unicode_escape = set.get_rule(&FluentRule::UnicodeEscape).unwrap();
    match &unicode_escape.kind {
        Combinator::Choice(branches) => {
            assert_eq!(branches.len(), 2);
        }
        other => panic!("expected Choice for unicode_escape, got {other:?}"),
    }

    let rendered = set.to_string();
    assert!(rendered.contains("entry: Resource"));
    assert!(rendered.contains("Message :="));
    assert!(rendered.contains("unicode_escape :="));
}

#[test]
fn interpreter_parses_fluent_example_file() {
    let input = include_str!("fluent_example.ftl");
    let program: Interpreter<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should compile");

    let events: Vec<Event<FluentRule>> = program
        .run(input.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .expect("fluent_example.ftl should parse cleanly");

    // Root Resource spans the entire file.
    assert_eq!(
        events.first(),
        Some(&Event::Enter {
            rule: FluentRule::Resource,
            location: 0,
        })
    );
    assert_eq!(
        events.last(),
        Some(&Event::Exit {
            rule: FluentRule::Resource,
            span: Span::new(0, input.len()),
        })
    );

    // Every Enter/Exit pair is properly nested and balanced.
    let mut stack = Vec::new();
    for event in &events {
        match event {
            Event::Enter { rule, .. } => stack.push(*rule),
            Event::Exit { rule, .. } => {
                assert_eq!(stack.pop(), Some(*rule), "mismatched Exit for {rule}");
            }
            Event::Token { span } => {
                assert!(span.slice_str(input).is_some(), "invalid token span {span}");
            }
        }
    }
    assert!(stack.is_empty(), "unclosed rules remaining: {stack:?}");

    // Helper to extract matched slices for all Exit events of a given rule.
    let rule_slices = |target: FluentRule| -> Vec<&str> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Exit { rule, span } if *rule == target => span.slice_str(input),
                _ => None,
            })
            .collect()
    };

    // No Junk should be produced — every line is valid Fluent syntax.
    assert!(
        rule_slices(FluentRule::Junk).is_empty(),
        "unexpected Junk entries: {:?}",
        rule_slices(FluentRule::Junk)
    );

    // Silent whitespace rules must never be emitted.
    for silent in [
        FluentRule::BlankInline,
        FluentRule::LineEnd,
        FluentRule::BlankBlock,
        FluentRule::Blank,
    ] {
        assert!(
            rule_slices(silent).is_empty(),
            "silent rule {silent} should not appear in output"
        );
    }

    // Two comments and two messages.
    assert_eq!(rule_slices(FluentRule::CommentLine).len(), 2);
    assert_eq!(rule_slices(FluentRule::Message).len(), 2);

    // Two select expressions with 3 regular variants and 2 default variants.
    assert_eq!(rule_slices(FluentRule::SelectExpression).len(), 2);
    assert_eq!(rule_slices(FluentRule::Variant).len(), 3);
    assert_eq!(rule_slices(FluentRule::DefaultVariant).len(), 2);
    assert_eq!(
        rule_slices(FluentRule::VariantKey),
        vec!["[one]", "[other]", "[male]", "[female]", "[other]"]
    );

    // Variable references across both messages.
    assert_eq!(
        rule_slices(FluentRule::VariableReference),
        vec![
            "$userName",
            "$userName",
            "$photoCount",
            "$photoCount",
            "$userGender",
        ]
    );
}

#[test]
fn tree_materializes_fluent_example_hierarchy() {
    let input = include_str!("fluent_example.ftl");
    let program: Interpreter<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should compile");

    let tree: Tree<FluentRule> = program
        .run(input.as_bytes())
        .into_tree()
        .expect("fluent_example.ftl should build a valid tree");

    let root = tree.root().expect("single Resource root");
    assert_eq!(root.rule(), Some(&FluentRule::Resource));
    assert_eq!(root.span(), Span::new(0, input.len()));

    // Top-level Resource contains 4 Entry nodes (2 comments, 2 messages); BlankBlock is silent.
    assert_eq!(root.children().len(), 4);
    assert!(
        root.children()
            .iter()
            .all(|child| child.rule() == Some(&FluentRule::Entry))
    );

    let entry_kinds: Vec<_> = root
        .children()
        .iter()
        .map(|entry| entry.children()[0].rule().copied().unwrap())
        .collect();
    assert_eq!(
        entry_kinds,
        vec![
            FluentRule::CommentLine,
            FluentRule::Message,
            FluentRule::CommentLine,
            FluentRule::Message,
        ]
    );

    // Check message identifiers directly from the materialized tree.
    let first_msg = &root.children()[1].children()[0];
    assert_eq!(first_msg.children()[0].rule(), Some(&FluentRule::Identifier));
    assert_eq!(first_msg.children()[0].slice_str(input), Some("hello-user"));

    let second_msg = &root.children()[3].children()[0];
    assert_eq!(
        second_msg.children()[0].rule(),
        Some(&FluentRule::Identifier)
    );
    assert_eq!(
        second_msg.children()[0].slice_str(input),
        Some("shared-photos")
    );
}

#[cfg(feature = "cranelift")]
#[test]
fn cranelift_jit_matches_interpreter_on_fluent_example() {
    use bunce::JitProgram;

    let input = include_str!("fluent_example.ftl");
    let interp: Interpreter<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should compile for interpreter");
    let jit: JitProgram<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should JIT-compile with Cranelift");

    let interp_tree = interp
        .run(input.as_bytes())
        .into_tree()
        .expect("interpreter tree");
    let jit_tree = jit
        .run(input.as_bytes())
        .into_tree()
        .expect("JIT tree");

    assert_eq!(jit_tree, interp_tree);
}
