use bunce::{
    ByteClass, BytePattern, Event, InterpreterCompiler, Node, ParseError, ParserSet, Program, Span,
    UnicodeClass, UnicodePattern, ValidationError,
};

fn run_both(set: ParserSet<&'static str>, input: &[u8]) -> Result<Vec<Event<&'static str>>, ParseError> {
    let interp = set
        .clone()
        .compile_with(&InterpreterCompiler)
        .expect("interpreter compile");
    let interp_res: Result<Vec<_>, _> = interp.run(input).collect();

    #[cfg(feature = "cranelift")]
    {
        use bunce::{JitCompiler, OptLevel};
        let jit = set
            .compile_with(&JitCompiler::new().with_opt_level(OptLevel::Speed))
            .expect("JIT compile");
        let jit_res: Result<Vec<_>, _> = jit.run(input).collect();
        assert_eq!(jit_res, interp_res, "JIT and Interpreter diverged");
    }

    interp_res
}

#[test]
fn byte_class_and_byte_run_operate_on_raw_bytes() {
    // Raw-byte class: 0x80..=0xFF or b'a'..=b'z', excluding 0xFF and b'x'
    let class = ByteClass::new()
        .range(0x80..=0xFF)
        .range(b'a'..=b'z')
        .not_byte(0xFF)
        .not_byte(b'x');

    let mut set = ParserSet::with_entry("root");
    set.add_rule(
        "root",
        Node::sequence(vec![
            Node::byte_class(class.clone()),
            Node::byte_run(class, 1, Some(3)),
            Node::byte_class(ByteClass::new().not_byte(b'\n')),
        ]),
    );

    let input = [0x80, b'a', 0xFE, b'b', 0xFF];
    let events = run_both(set.clone(), &input).expect("should match raw bytes");
    assert_eq!(
        events,
        vec![
            Event::Enter {
                rule: "root",
                location: 0,
            },
            Event::Token {
                span: Span::new(0, 1),
            },
            // Fused single token for the 3-byte run [b'a', 0xFE, b'b']
            Event::Token {
                span: Span::new(1, 4),
            },
            // Exclusion-only class [!0x0A] matches 0xFF
            Event::Token {
                span: Span::new(4, 5),
            },
            Event::Exit {
                rule: "root",
                span: Span::new(0, 5),
            },
        ]
    );

    // Excluded byte b'x' fails the first byte_class.
    let err = run_both(set.clone(), &[b'x', b'a', b'b']).unwrap_err();
    assert_eq!(err.location, 0);

    // Run stops before excluded 0xFF; fewer than min=1 bytes fails at offset 1.
    let err = run_both(set, &[0x80, 0xFF, b'a']).unwrap_err();
    assert_eq!(err.location, 1);
}

#[test]
fn take_bytes_matches_fixed_length_raw_slice() {
    let mut set = ParserSet::with_entry("frame");
    set.add_rule(
        "frame",
        Node::sequence(vec![
            Node::take_bytes(0).with_exported(false),
            Node::take_bytes(4),
            Node::eof().with_exported(false),
        ]),
    );

    let events = run_both(set.clone(), &[0xDE, 0xAD, 0xBE, 0xEF]).expect("4-byte frame");
    assert_eq!(
        events,
        vec![
            Event::Enter {
                rule: "frame",
                location: 0,
            },
            Event::Token {
                span: Span::new(0, 4),
            },
            Event::Exit {
                rule: "frame",
                span: Span::new(0, 4),
            },
        ]
    );

    let err = run_both(set, &[0xDE, 0xAD, 0xBE]).unwrap_err();
    assert_eq!(err.location, 0);
}

#[test]
fn utf8_class_and_utf8_string_count_scalar_values_as_single_token() {
    // Exclusion-only UnicodeClass: anything except '\n' and ','
    let non_delim = UnicodeClass::new().not_char('\n').not_char(',');
    // ASCII-only UnicodeClass fast path
    let ascii_word = UnicodeClass::new()
        .range('a'..='z')
        .range('A'..='Z')
        .not_char('z');

    let mut set = ParserSet::with_entry("pair");
    set.add_rule(
        "pair",
        Node::sequence(vec![
            Node::utf8_string(ascii_word, 1, None),
            Node::unicode(UnicodePattern::Char(',')).with_exported(false),
            // Exact 2 Unicode scalar values (multi-byte: 'é' = 2 bytes, '🚀' = 4 bytes)
            Node::utf8_string(non_delim.clone(), 2, Some(2)),
            Node::utf8_class(non_delim),
            Node::eof().with_exported(false),
        ]),
    );

    let input = "Hello,é🚀!";
    let events = run_both(set.clone(), input.as_bytes()).expect("valid utf8 pair");
    assert_eq!(
        events,
        vec![
            Event::Enter {
                rule: "pair",
                location: 0,
            },
            Event::Token {
                span: Span::new(0, 5), // "Hello"
            },
            Event::Token {
                span: Span::new(6, 12), // "é🚀" (2 chars, 6 bytes)
            },
            Event::Token {
                span: Span::new(12, 13), // "!"
            },
            Event::Exit {
                rule: "pair",
                span: Span::new(0, 13),
            },
        ]
    );

    // Only 1 char before ',' fails min=2 on utf8_string.
    let err = run_both(set, "Hi,é".as_bytes()).unwrap_err();
    assert_eq!(err.location, 3);
}

#[test]
fn eventually_skips_prefix_until_target_matches() {
    let mut set = ParserSet::with_entry("doc");
    set.add_rule(
        "marker",
        Node::unicode(UnicodePattern::Str("END".into())),
    );
    set.add_rule("doc", Node::eventually(Node::rule_ref("marker")));

    let input = b"\xFFnoise before END trailing";
    let events = run_both(set.clone(), input).expect("finds END");
    assert_eq!(
        events,
        vec![
            Event::Enter {
                rule: "doc",
                location: 0,
            },
            Event::Enter {
                rule: "marker",
                location: 14,
            },
            Event::Token {
                span: Span::new(14, 17),
            },
            Event::Exit {
                rule: "marker",
                span: Span::new(14, 17),
            },
            Event::Exit {
                rule: "doc",
                span: Span::new(0, 17),
            },
        ]
    );

    let err = run_both(set, b"no marker here").unwrap_err();
    assert_eq!(
        err,
        ParseError {
            location: 0,
            expected: Vec::new(),
        }
    );
}

#[test]
fn repeat_until_stops_without_consuming_terminator() {
    let mut set = ParserSet::with_entry("quoted");
    set.add_rule(
        "quoted",
        Node::sequence(vec![
            Node::unicode(UnicodePattern::Char('"')).with_exported(false),
            Node::repeat_until(
                Node::unicode(UnicodePattern::Any),
                Node::unicode(UnicodePattern::Char('"')),
            ),
            Node::unicode(UnicodePattern::Char('"')).with_exported(false),
            Node::eof().with_exported(false),
        ]),
    );

    let events = run_both(set.clone(), b"\"ab\"").expect("quoted string");
    assert_eq!(
        events,
        vec![
            Event::Enter {
                rule: "quoted",
                location: 0,
            },
            Event::Token {
                span: Span::new(1, 2),
            },
            Event::Token {
                span: Span::new(2, 3),
            },
            Event::Exit {
                rule: "quoted",
                span: Span::new(0, 4),
            },
        ]
    );

    // Missing closing quote fails at EOF (offset 3).
    let err = run_both(set, b"\"ab").unwrap_err();
    assert_eq!(err.location, 3);
}

#[test]
fn recognize_coalesces_sub_expression_into_single_token() {
    let mut set = ParserSet::with_entry("number");
    set.add_rule(
        "digits",
        Node::one_or_more(Node::raw_bytes(BytePattern::Range(b'0'..=b'9'))),
    );
    set.add_rule(
        "number",
        Node::sequence(vec![
            Node::recognize(Node::sequence(vec![
                Node::optional(Node::raw_bytes(BytePattern::Byte(b'-'))),
                Node::rule_ref("digits"),
                Node::optional(Node::sequence(vec![
                    Node::raw_bytes(BytePattern::Byte(b'.')),
                    Node::rule_ref("digits"),
                ])),
            ])),
            Node::eof().with_exported(false),
        ]),
    );

    let events = run_both(set.clone(), b"-42.5").expect("number");
    // Inner `digits` Enter/Exit and per-digit Token events are suppressed;
    // only one coalesced Token [0..5] is emitted.
    assert_eq!(
        events,
        vec![
            Event::Enter {
                rule: "number",
                location: 0,
            },
            Event::Token {
                span: Span::new(0, 5),
            },
            Event::Exit {
                rule: "number",
                span: Span::new(0, 5),
            },
        ]
    );

    let err = run_both(set, b"-abc").unwrap_err();
    assert_eq!(err.location, 1);
}

#[test]
fn label_records_expected_descriptions_in_parse_error() {
    let mut set = ParserSet::with_entry("value");
    set.add_rule(
        "value",
        Node::choice(vec![
            Node::label(
                Node::byte_run(ByteClass::new().range(b'a'..=b'z'), 1, None),
                "identifier",
            ),
            Node::label(
                Node::byte_run(ByteClass::new().range(b'0'..=b'9'), 1, None),
                "integer",
            ),
        ]),
    );

    let err = run_both(set, b"!!!").unwrap_err();
    assert_eq!(
        err,
        ParseError {
            location: 0,
            expected: vec!["identifier".into(), "integer".into()],
        }
    );
    assert_eq!(
        err.to_string(),
        "parse failed at byte offset 0: expected identifier, integer"
    );
}

#[test]
fn validation_checks_new_atoms_and_combinators() {
    let mut set = ParserSet::with_entry("bad");
    set.add_rule(
        "bad",
        Node::sequence(vec![
            Node::byte_class(ByteClass::new().range(0x20..=0x10)),
            Node::byte_run(ByteClass::new().not_range(b'z'..=b'a'), 4, Some(2)),
            Node::utf8_class(UnicodeClass::new().range('z'..='a')),
            Node::utf8_string(UnicodeClass::new(), 3, Some(1)),
            Node::eventually(Node::rule_ref("missing_eventually")),
            Node::repeat_until(
                Node::rule_ref("missing_body"),
                Node::rule_ref("missing_until"),
            ),
            Node::recognize(Node::rule_ref("missing_recognize")),
            Node::label(Node::rule_ref("missing_label"), "lbl"),
        ]),
    );

    let errors = set.validate().unwrap_err();
    assert!(errors.contains(&ValidationError::EmptyRange { rule: "bad" }));
    assert!(errors.contains(&ValidationError::InvalidRepeatBounds {
        rule: "bad",
        min: 4,
        max: 2,
    }));
    assert!(errors.contains(&ValidationError::InvalidRepeatBounds {
        rule: "bad",
        min: 3,
        max: 1,
    }));
    for target in [
        "missing_eventually",
        "missing_body",
        "missing_until",
        "missing_recognize",
        "missing_label",
    ] {
        assert!(errors.contains(&ValidationError::UndefinedRule {
            from: "bad",
            target,
        }));
    }
}

fn collect_raw_stream(
    set: ParserSet<&'static str>,
    input: &[u8],
) -> Vec<Result<Event<&'static str>, ParseError>> {
    let interp = set
        .clone()
        .compile_with(&InterpreterCompiler)
        .expect("interpreter compile");
    let interp_items: Vec<_> = interp.run(input).collect();

    #[cfg(feature = "cranelift")]
    {
        use bunce::{JitCompiler, OptLevel};
        let jit = set
            .compile_with(&JitCompiler::new().with_opt_level(OptLevel::Speed))
            .expect("JIT compile");
        let jit_items: Vec<_> = jit.run(input).collect();
        assert_eq!(jit_items, interp_items, "JIT and Interpreter streams diverged");
    }

    interp_items
}

#[test]
fn streams_committed_events_before_trailing_parse_error() {
    let mut set = ParserSet::with_entry("doc");
    set.add_rule(
        "item",
        Node::sequence(vec![
            Node::byte_run(ByteClass::new().range(b'a'..=b'z'), 1, None),
            Node::raw_bytes(BytePattern::Byte(b'\n')).with_exported(false),
        ]),
    );
    set.add_rule(
        "doc",
        Node::sequence(vec![
            Node::one_or_more(Node::rule_ref("item")),
            Node::eof().with_exported(false),
        ]),
    );

    // Two valid items followed by an invalid tail: committed items are streamed
    // before the trailing EOF error is yielded.
    let items = collect_raw_stream(set, b"abc\ndef\n!!!");
    assert_eq!(
        items,
        vec![
            Ok(Event::Enter {
                rule: "doc",
                location: 0,
            }),
            Ok(Event::Enter {
                rule: "item",
                location: 0,
            }),
            Ok(Event::Token {
                span: Span::new(0, 3),
            }),
            Ok(Event::Exit {
                rule: "item",
                span: Span::new(0, 4),
            }),
            Ok(Event::Enter {
                rule: "item",
                location: 4,
            }),
            Ok(Event::Token {
                span: Span::new(4, 7),
            }),
            Ok(Event::Exit {
                rule: "item",
                span: Span::new(4, 8),
            }),
            Err(ParseError {
                location: 8,
                expected: Vec::new(),
            }),
        ]
    );
}

#[test]
fn speculative_backtracking_branches_never_leak_events() {
    let mut set = ParserSet::with_entry("root");
    set.add_rule(
        "root",
        Node::choice(vec![
            Node::sequence(vec![
                Node::unicode(UnicodePattern::Str("ab".into())),
                Node::unicode(UnicodePattern::Char('X')),
            ]),
            Node::sequence(vec![
                Node::unicode(UnicodePattern::Str("ab".into())),
                Node::unicode(UnicodePattern::Char('Y')),
            ]),
        ]),
    );

    // First branch fails after matching "ab"; its speculative token must not leak.
    let ok_items = collect_raw_stream(set.clone(), b"abY");
    assert_eq!(
        ok_items,
        vec![
            Ok(Event::Enter {
                rule: "root",
                location: 0,
            }),
            Ok(Event::Token {
                span: Span::new(0, 2),
            }),
            Ok(Event::Token {
                span: Span::new(2, 3),
            }),
            Ok(Event::Exit {
                rule: "root",
                span: Span::new(0, 3),
            }),
        ]
    );

    // On "abZ", first branch rolls back cleanly; second (last) branch streams its
    // committed "ab" token and then yields the parse error at offset 2.
    let err_items = collect_raw_stream(set, b"abZ");
    assert_eq!(
        err_items,
        vec![
            Ok(Event::Enter {
                rule: "root",
                location: 0,
            }),
            Ok(Event::Token {
                span: Span::new(0, 2),
            }),
            Err(ParseError {
                location: 2,
                expected: Vec::new(),
            }),
        ]
    );
}

#[test]
fn streaming_supports_early_stop_without_consuming_full_input() {
    let mut set = ParserSet::with_entry("stream");
    set.add_rule("item", Node::raw_bytes(BytePattern::Byte(b'a')));
    set.add_rule("stream", Node::zero_or_more(Node::rule_ref("item")));

    let input = vec![b'a'; 100_000];
    let expected = vec![
        Event::Enter {
            rule: "stream",
            location: 0,
        },
        Event::Enter {
            rule: "item",
            location: 0,
        },
        Event::Token {
            span: Span::new(0, 1),
        },
        Event::Exit {
            rule: "item",
            span: Span::new(0, 1),
        },
    ];

    let interp = set
        .clone()
        .compile_with(&InterpreterCompiler)
        .expect("interpreter compile");
    let first_four: Vec<_> = interp
        .run(&input)
        .take(4)
        .collect::<Result<Vec<_>, _>>()
        .expect("first item");
    assert_eq!(first_four, expected);

    #[cfg(feature = "cranelift")]
    {
        use bunce::JitCompiler;
        let jit = set.compile_with(&JitCompiler::new()).expect("JIT compile");
        let jit_first_four: Vec<_> = jit
            .run(&input)
            .take(4)
            .collect::<Result<Vec<_>, _>>()
            .expect("JIT first item");
        assert_eq!(jit_first_four, expected);
    }
}
