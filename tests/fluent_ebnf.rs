use std::fmt::{self, Display};

use bunce::{
    Atom, Combinator, Event, Interpreter, Node, ParserSet, Program, ProgramOutput, Span, Tree,
    UnicodePattern,
};

/// All 46 rules defined in `fluent.ebnf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FluentRule {
    Resource,
    Entry,
    Message,
    Term,
    CommentLine,
    CommentChar,
    Junk,
    JunkLine,
    Attribute,
    Pattern,
    PatternElement,
    InlineText,
    BlockText,
    InlinePlaceable,
    BlockPlaceable,
    InlineExpression,
    StringLiteral,
    NumberLiteral,
    FunctionReference,
    MessageReference,
    TermReference,
    VariableReference,
    AttributeAccessor,
    CallArguments,
    ArgumentList,
    Argument,
    NamedArgument,
    SelectExpression,
    VariantList,
    Variant,
    DefaultVariant,
    VariantKey,
    Identifier,
    AnyChar,
    SpecialTextChar,
    TextChar,
    IndentedChar,
    SpecialQuotedChar,
    SpecialEscape,
    UnicodeEscape,
    QuotedChar,
    Digits,
    BlankInline,
    LineEnd,
    BlankBlock,
    Blank,
}

impl Display for FluentRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            FluentRule::Resource => "Resource",
            FluentRule::Entry => "Entry",
            FluentRule::Message => "Message",
            FluentRule::Term => "Term",
            FluentRule::CommentLine => "CommentLine",
            FluentRule::CommentChar => "comment_char",
            FluentRule::Junk => "Junk",
            FluentRule::JunkLine => "junk_line",
            FluentRule::Attribute => "Attribute",
            FluentRule::Pattern => "Pattern",
            FluentRule::PatternElement => "PatternElement",
            FluentRule::InlineText => "inline_text",
            FluentRule::BlockText => "block_text",
            FluentRule::InlinePlaceable => "inline_placeable",
            FluentRule::BlockPlaceable => "block_placeable",
            FluentRule::InlineExpression => "InlineExpression",
            FluentRule::StringLiteral => "StringLiteral",
            FluentRule::NumberLiteral => "NumberLiteral",
            FluentRule::FunctionReference => "FunctionReference",
            FluentRule::MessageReference => "MessageReference",
            FluentRule::TermReference => "TermReference",
            FluentRule::VariableReference => "VariableReference",
            FluentRule::AttributeAccessor => "AttributeAccessor",
            FluentRule::CallArguments => "CallArguments",
            FluentRule::ArgumentList => "argument_list",
            FluentRule::Argument => "Argument",
            FluentRule::NamedArgument => "NamedArgument",
            FluentRule::SelectExpression => "SelectExpression",
            FluentRule::VariantList => "variant_list",
            FluentRule::Variant => "Variant",
            FluentRule::DefaultVariant => "DefaultVariant",
            FluentRule::VariantKey => "VariantKey",
            FluentRule::Identifier => "Identifier",
            FluentRule::AnyChar => "any_char",
            FluentRule::SpecialTextChar => "special_text_char",
            FluentRule::TextChar => "text_char",
            FluentRule::IndentedChar => "indented_char",
            FluentRule::SpecialQuotedChar => "special_quoted_char",
            FluentRule::SpecialEscape => "special_escape",
            FluentRule::UnicodeEscape => "unicode_escape",
            FluentRule::QuotedChar => "quoted_char",
            FluentRule::Digits => "digits",
            FluentRule::BlankInline => "blank_inline",
            FluentRule::LineEnd => "line_end",
            FluentRule::BlankBlock => "blank_block",
            FluentRule::Blank => "blank",
        };
        f.write_str(name)
    }
}

fn ch(c: char) -> Node<FluentRule> {
    Node::unicode(UnicodePattern::Char(c))
}

fn silent_ch(c: char) -> Node<FluentRule> {
    ch(c).with_exported(false)
}

fn lit(s: &str) -> Node<FluentRule> {
    Node::unicode(UnicodePattern::Str(s.to_owned()))
}

fn silent_lit(s: &str) -> Node<FluentRule> {
    lit(s).with_exported(false)
}

fn range(start: char, end: char) -> Node<FluentRule> {
    Node::unicode(UnicodePattern::Range(start..=end))
}

fn rule(r: FluentRule) -> Node<FluentRule> {
    Node::rule_ref(r)
}

fn silent_rule(r: FluentRule) -> Node<FluentRule> {
    rule(r).with_exported(false)
}

fn hex_digit() -> Node<FluentRule> {
    Node::choice(vec![
        range('0', '9'),
        range('a', 'f'),
        range('A', 'F'),
    ])
}

/// Builds the full Fluent (FTL) parser-combinator set from `fluent.ebnf`.
fn build_fluent_parser_set() -> ParserSet<FluentRule> {
    use FluentRule::*;

    let mut set = ParserSet::with_entry(Resource);

    // Resource ::= (Entry | blank_block | Junk)*
    set.add_rule(
        Resource,
        Node::zero_or_more(Node::choice(vec![
            rule(Entry),
            silent_rule(BlankBlock),
            rule(Junk),
        ])),
    );

    // Entry ::= (Message line_end) | (Term line_end) | CommentLine
    set.add_rule(
        Entry,
        Node::choice(vec![
            Node::sequence(vec![rule(Message), silent_rule(LineEnd)]),
            Node::sequence(vec![rule(Term), silent_rule(LineEnd)]),
            rule(CommentLine),
        ]),
    );

    // Message ::= Identifier blank_inline? "=" blank_inline? ((Pattern Attribute*) | (Attribute+))
    set.add_rule(
        Message,
        Node::sequence(vec![
            rule(Identifier),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            silent_ch('='),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            Node::choice(vec![
                Node::sequence(vec![rule(Pattern), Node::zero_or_more(rule(Attribute))]),
                Node::one_or_more(rule(Attribute)),
            ]),
        ]),
    );

    // Term ::= "-" Identifier blank_inline? "=" blank_inline? Pattern Attribute*
    set.add_rule(
        Term,
        Node::sequence(vec![
            silent_ch('-'),
            rule(Identifier),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            silent_ch('='),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            rule(Pattern),
            Node::zero_or_more(rule(Attribute)),
        ]),
    );

    // CommentLine ::= ("###" | "##" | "#") ("\u0020" comment_char*)? line_end
    set.add_rule(
        CommentLine,
        Node::sequence(vec![
            Node::choice(vec![lit("###"), lit("##"), lit("#")]),
            Node::optional(Node::sequence(vec![
                silent_ch('\u{0020}'),
                Node::zero_or_more(rule(CommentChar)),
            ])),
            silent_rule(LineEnd),
        ]),
    );

    // comment_char ::= any_char - line_end
    set.add_rule(
        CommentChar,
        Node::sequence(vec![Node::not(rule(LineEnd)), rule(AnyChar)]),
    );

    // Junk ::= junk_line (junk_line - "#" - "-" - [a-zA-Z])*
    set.add_rule(
        Junk,
        Node::sequence(vec![
            rule(JunkLine),
            Node::zero_or_more(Node::sequence(vec![
                Node::not(Node::choice(vec![
                    ch('#'),
                    ch('-'),
                    range('a', 'z'),
                    range('A', 'Z'),
                ])),
                rule(JunkLine),
            ])),
        ]),
    );

    // junk_line ::= /[^\n]*/ ("\u000A" | EOF)
    set.add_rule(
        JunkLine,
        Node::sequence(vec![
            Node::zero_or_more(Node::sequence(vec![
                Node::not(ch('\n')),
                Node::unicode(UnicodePattern::Any),
            ])),
            Node::choice(vec![ch('\u{000A}'), Node::eof()]),
        ]),
    );

    // Attribute ::= line_end blank? "." Identifier blank_inline? "=" blank_inline? Pattern
    set.add_rule(
        Attribute,
        Node::sequence(vec![
            silent_rule(LineEnd),
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_ch('.'),
            rule(Identifier),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            silent_ch('='),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            rule(Pattern),
        ]),
    );

    // Pattern ::= PatternElement+
    set.add_rule(Pattern, Node::one_or_more(rule(PatternElement)));

    // PatternElement ::= inline_text | block_text | inline_placeable | block_placeable
    set.add_rule(
        PatternElement,
        Node::choice(vec![
            rule(InlineText),
            rule(BlockText),
            rule(InlinePlaceable),
            rule(BlockPlaceable),
        ]),
    );

    // inline_text ::= text_char+
    set.add_rule(InlineText, Node::one_or_more(rule(TextChar)));

    // block_text ::= blank_block blank_inline indented_char inline_text?
    set.add_rule(
        BlockText,
        Node::sequence(vec![
            silent_rule(BlankBlock),
            silent_rule(BlankInline),
            rule(IndentedChar),
            Node::optional(rule(InlineText)),
        ]),
    );

    // inline_placeable ::= "{" blank? (SelectExpression | InlineExpression) blank? "}"
    set.add_rule(
        InlinePlaceable,
        Node::sequence(vec![
            silent_ch('{'),
            Node::optional(silent_rule(Blank)).with_exported(false),
            Node::choice(vec![rule(SelectExpression), rule(InlineExpression)]),
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_ch('}'),
        ]),
    );

    // block_placeable ::= blank_block blank_inline? inline_placeable
    set.add_rule(
        BlockPlaceable,
        Node::sequence(vec![
            silent_rule(BlankBlock),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            rule(InlinePlaceable),
        ]),
    );

    // InlineExpression ::= StringLiteral | NumberLiteral | FunctionReference
    //                    | MessageReference | TermReference | VariableReference | inline_placeable
    set.add_rule(
        InlineExpression,
        Node::choice(vec![
            rule(StringLiteral),
            rule(NumberLiteral),
            rule(FunctionReference),
            rule(MessageReference),
            rule(TermReference),
            rule(VariableReference),
            rule(InlinePlaceable),
        ]),
    );

    // StringLiteral ::= "\"" quoted_char* "\""
    set.add_rule(
        StringLiteral,
        Node::sequence(vec![
            silent_ch('"'),
            Node::zero_or_more(rule(QuotedChar)),
            silent_ch('"'),
        ]),
    );

    // NumberLiteral ::= "-"? digits ("." digits)?
    set.add_rule(
        NumberLiteral,
        Node::sequence(vec![
            Node::optional(ch('-')),
            rule(Digits),
            Node::optional(Node::sequence(vec![ch('.'), rule(Digits)])),
        ]),
    );

    // FunctionReference ::= Identifier CallArguments
    set.add_rule(
        FunctionReference,
        Node::sequence(vec![rule(Identifier), rule(CallArguments)]),
    );

    // MessageReference ::= Identifier AttributeAccessor?
    set.add_rule(
        MessageReference,
        Node::sequence(vec![
            rule(Identifier),
            Node::optional(rule(AttributeAccessor)),
        ]),
    );

    // TermReference ::= "-" Identifier AttributeAccessor? CallArguments?
    set.add_rule(
        TermReference,
        Node::sequence(vec![
            silent_ch('-'),
            rule(Identifier),
            Node::optional(rule(AttributeAccessor)),
            Node::optional(rule(CallArguments)),
        ]),
    );

    // VariableReference ::= "$" Identifier
    set.add_rule(
        VariableReference,
        Node::sequence(vec![silent_ch('$'), rule(Identifier)]),
    );

    // AttributeAccessor ::= "." Identifier
    set.add_rule(
        AttributeAccessor,
        Node::sequence(vec![silent_ch('.'), rule(Identifier)]),
    );

    // CallArguments ::= blank? "(" blank? argument_list blank? ")"
    set.add_rule(
        CallArguments,
        Node::sequence(vec![
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_ch('('),
            Node::optional(silent_rule(Blank)).with_exported(false),
            rule(ArgumentList),
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_ch(')'),
        ]),
    );

    // argument_list ::= (Argument blank? "," blank?)* Argument?
    set.add_rule(
        ArgumentList,
        Node::sequence(vec![
            Node::zero_or_more(Node::sequence(vec![
                rule(Argument),
                Node::optional(silent_rule(Blank)).with_exported(false),
                silent_ch(','),
                Node::optional(silent_rule(Blank)).with_exported(false),
            ])),
            Node::optional(rule(Argument)),
        ]),
    );

    // Argument ::= NamedArgument | InlineExpression
    set.add_rule(
        Argument,
        Node::choice(vec![rule(NamedArgument), rule(InlineExpression)]),
    );

    // NamedArgument ::= Identifier blank? ":" blank? (StringLiteral | NumberLiteral)
    set.add_rule(
        NamedArgument,
        Node::sequence(vec![
            rule(Identifier),
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_ch(':'),
            Node::optional(silent_rule(Blank)).with_exported(false),
            Node::choice(vec![rule(StringLiteral), rule(NumberLiteral)]),
        ]),
    );

    // SelectExpression ::= InlineExpression blank? "->" blank_inline? variant_list
    set.add_rule(
        SelectExpression,
        Node::sequence(vec![
            rule(InlineExpression),
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_lit("->"),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            rule(VariantList),
        ]),
    );

    // variant_list ::= Variant* DefaultVariant Variant* line_end
    set.add_rule(
        VariantList,
        Node::sequence(vec![
            Node::zero_or_more(rule(Variant)),
            rule(DefaultVariant),
            Node::zero_or_more(rule(Variant)),
            silent_rule(LineEnd),
        ]),
    );

    // Variant ::= line_end blank? VariantKey blank_inline? Pattern
    set.add_rule(
        Variant,
        Node::sequence(vec![
            silent_rule(LineEnd),
            Node::optional(silent_rule(Blank)).with_exported(false),
            rule(VariantKey),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            rule(Pattern),
        ]),
    );

    // DefaultVariant ::= line_end blank? "*" VariantKey blank_inline? Pattern
    set.add_rule(
        DefaultVariant,
        Node::sequence(vec![
            silent_rule(LineEnd),
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_ch('*'),
            rule(VariantKey),
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            rule(Pattern),
        ]),
    );

    // VariantKey ::= "[" blank? (NumberLiteral | Identifier) blank? "]"
    set.add_rule(
        VariantKey,
        Node::sequence(vec![
            silent_ch('['),
            Node::optional(silent_rule(Blank)).with_exported(false),
            Node::choice(vec![rule(NumberLiteral), rule(Identifier)]),
            Node::optional(silent_rule(Blank)).with_exported(false),
            silent_ch(']'),
        ]),
    );

    // Identifier ::= [a-zA-Z] [a-zA-Z0-9_-]*
    set.add_rule(
        Identifier,
        Node::sequence(vec![
            Node::choice(vec![range('a', 'z'), range('A', 'Z')]),
            Node::zero_or_more(Node::choice(vec![
                range('a', 'z'),
                range('A', 'Z'),
                range('0', '9'),
                ch('_'),
                ch('-'),
            ])),
        ]),
    );

    // any_char ::= [\u{0}-\u{10FFFF}]
    set.add_rule(AnyChar, range('\u{0}', '\u{10FFFF}'));

    // special_text_char ::= "{" | "}"
    set.add_rule(
        SpecialTextChar,
        Node::unicode(UnicodePattern::OneOf(vec!['{', '}'])).with_exported(false),
    );

    // text_char ::= any_char - special_text_char - line_end
    set.add_rule(
        TextChar,
        Node::sequence(vec![
            Node::not(rule(SpecialTextChar)),
            Node::not(rule(LineEnd)),
            rule(AnyChar),
        ]),
    );

    // indented_char ::= text_char - "[" - "*" - "."
    set.add_rule(
        IndentedChar,
        Node::sequence(vec![
            Node::not(Node::unicode(UnicodePattern::OneOf(vec!['[', '*', '.']))),
            rule(TextChar),
        ]),
    );

    // special_quoted_char ::= "\"" | "\\"
    set.add_rule(
        SpecialQuotedChar,
        Node::unicode(UnicodePattern::OneOf(vec!['"', '\\'])).with_exported(false),
    );

    // special_escape ::= "\\" special_quoted_char
    set.add_rule(
        SpecialEscape,
        Node::sequence(vec![
            silent_ch('\\'),
            rule(SpecialQuotedChar).with_exported(true),
        ]),
    );

    // unicode_escape ::= ("\\u" /[0-9a-fA-F]{4}/) | ("\\U" /[0-9a-fA-F]{6}/)
    set.add_rule(
        UnicodeEscape,
        Node::choice(vec![
            Node::sequence(vec![
                silent_lit("\\u"),
                Node::repeat(hex_digit(), 4, Some(4)),
            ]),
            Node::sequence(vec![
                silent_lit("\\U"),
                Node::repeat(hex_digit(), 6, Some(6)),
            ]),
        ]),
    );

    // quoted_char ::= (any_char - special_quoted_char - line_end) | special_escape | unicode_escape
    set.add_rule(
        QuotedChar,
        Node::choice(vec![
            Node::sequence(vec![
                Node::not(rule(SpecialQuotedChar)),
                Node::not(rule(LineEnd)),
                rule(AnyChar),
            ]),
            rule(SpecialEscape),
            rule(UnicodeEscape),
        ]),
    );

    // digits ::= [0-9]+
    set.add_rule(Digits, Node::one_or_more(range('0', '9')));

    // blank_inline ::= "\u0020"+
    set.add_rule(
        BlankInline,
        Node::one_or_more(ch('\u{0020}')).with_exported(false),
    );

    // line_end ::= "\u000D\u000A" | "\u000A" | EOF
    set.add_rule(
        LineEnd,
        Node::choice(vec![lit("\r\n"), ch('\n'), Node::eof()]).with_exported(false),
    );

    // blank_block ::= (blank_inline? line_end)+
    set.add_rule(
        BlankBlock,
        Node::one_or_more(Node::sequence(vec![
            Node::optional(silent_rule(BlankInline)).with_exported(false),
            silent_rule(LineEnd),
        ]))
        .with_exported(false),
    );

    // blank ::= (blank_inline | line_end)+
    set.add_rule(
        Blank,
        Node::one_or_more(Node::choice(vec![
            silent_rule(BlankInline),
            silent_rule(LineEnd),
        ]))
        .with_exported(false),
    );

    set
}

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
