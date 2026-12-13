use std::fmt::Display;
use std::hash::Hash;

use crate::output::ProgramOutput;
use crate::parser_set::ParserSet;

/// A backend program that can be constructed from a [`ParserSet`] and executed
/// over a byte slice to produce a stream of [`Event`](crate::Event)s.
pub trait Program<N: Display + Hash>: Sized {
    /// Error returned when a [`ParserSet`] cannot be converted into this program.
    type Error;

    /// Stream of span and enter/exit events returned by [`Program::run`].
    type Output<'a>: ProgramOutput<N>
    where
        Self: 'a;

    /// Constructs a program by consuming a [`ParserSet`].
    fn from_parser(parser: ParserSet<N>) -> Result<Self, Self::Error>;

    /// Runs this program against `input`, returning a [`ProgramOutput`] iterator
    /// of span and rule enter/exit events.
    fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::UnicodePattern;
    use crate::combinator::Node;
    use crate::output::{Event, Span};
    use crate::parser_set::ValidationError;
    use std::vec::IntoIter;

    struct MockOutput<N: Display + Hash> {
        events: IntoIter<Result<Event<N>, &'static str>>,
    }

    impl<N: Display + Hash> Iterator for MockOutput<N> {
        type Item = Result<Event<N>, &'static str>;

        fn next(&mut self) -> Option<Self::Item> {
            self.events.next()
        }
    }

    impl<N: Display + Hash> ProgramOutput<N> for MockOutput<N> {
        type Error = &'static str;
    }

    struct MockBackend<N: Display + Hash> {
        entry: Option<N>,
        rule_count: usize,
    }

    impl<N: Display + Hash + Eq + Clone> Program<N> for MockBackend<N> {
        type Error = Vec<ValidationError<N>>;
        type Output<'a>
            = MockOutput<N>
        where
            Self: 'a;

        fn from_parser(parser: ParserSet<N>) -> Result<Self, Self::Error> {
            parser.validate()?;
            Ok(Self {
                rule_count: parser.len(),
                entry: parser.entry().cloned(),
            })
        }

        fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a> {
            let events = match &self.entry {
                Some(rule) if !input.is_empty() => vec![
                    Ok(Event::Enter {
                        rule: rule.clone(),
                        location: 0,
                    }),
                    Ok(Event::Token {
                        span: Span::new(0, input.len()),
                    }),
                    Ok(Event::Exit {
                        rule: rule.clone(),
                        span: Span::new(0, input.len()),
                    }),
                ],
                Some(_) => vec![Err("empty input")],
                None => vec![Err("no entry rule")],
            };
            MockOutput {
                events: events.into_iter(),
            }
        }
    }

    #[test]
    fn program_trait_constructs_backend_from_parser_set() {
        let mut set = ParserSet::with_entry("tag");
        set.add_rule(
            "tag",
            Node::one_or_more(Node::unicode(UnicodePattern::Range('a'..='z'))),
        );

        let program = MockBackend::from_parser(set.clone()).expect("valid parser set");
        assert_eq!(program.entry, Some("tag"));
        assert_eq!(program.rule_count, 1);

        let via_into: MockBackend<_> = set.into_program().expect("valid parser set");
        assert_eq!(via_into.entry, Some("tag"));
        assert_eq!(via_into.rule_count, 1);
    }

    #[test]
    fn program_trait_runs_on_input_and_yields_output_events() {
        let mut set = ParserSet::with_entry("tag");
        set.add_rule(
            "tag",
            Node::one_or_more(Node::unicode(UnicodePattern::Range('a'..='z'))),
        );

        let program: MockBackend<_> = set.into_program().expect("valid parser set");
        let events: Vec<_> = program
            .run(b"hello")
            .collect::<Result<Vec<_>, _>>()
            .expect("valid parse");

        assert_eq!(
            events,
            vec![
                Event::Enter {
                    rule: "tag",
                    location: 0,
                },
                Event::Token {
                    span: Span::new(0, 5),
                },
                Event::Exit {
                    rule: "tag",
                    span: Span::new(0, 5),
                },
            ]
        );

        let err = program
            .run(b"")
            .collect::<Result<Vec<_>, _>>()
            .unwrap_err();
        assert_eq!(err, "empty input");
    }

    #[test]
    fn program_trait_propagates_backend_errors() {
        let set: ParserSet<&str> = ParserSet::with_entry("missing");
        let errors = set.into_program::<MockBackend<_>>().err().unwrap();
        assert_eq!(errors, vec![ValidationError::MissingEntry("missing")]);
    }
}
