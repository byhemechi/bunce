use std::fmt::{self, Display};
use std::hash::Hash;
use std::ops::Range;

use crate::tree::{Tree, TreeError};

/// A byte offset into the input stream.
pub type Location = usize;

/// A half-open byte span `[start, end)` in the input stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    /// Inclusive start byte offset.
    pub start: Location,
    /// Exclusive end byte offset.
    pub end: Location,
}

impl Span {
    /// Creates a new byte span `[start, end)`.
    pub const fn new(start: Location, end: Location) -> Self {
        Self { start, end }
    }

    /// Returns the length of the span in bytes.
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if the span covers zero bytes.
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Converts this span into a standard [`Range<usize>`].
    pub const fn as_range(&self) -> Range<usize> {
        self.start..self.end
    }

    /// Slices `input` by this span, returning `None` if out of bounds.
    pub fn slice_bytes<'a>(&self, input: &'a [u8]) -> Option<&'a [u8]> {
        input.get(self.as_range())
    }

    /// Slices `input` by this span, returning `None` if out of bounds or not on
    /// UTF-8 character boundaries.
    pub fn slice_str<'a>(&self, input: &'a str) -> Option<&'a str> {
        input.get(self.as_range())
    }
}

impl From<Range<usize>> for Span {
    fn from(range: Range<usize>) -> Self {
        Self {
            start: range.start,
            end: range.end,
        }
    }
}

impl From<Span> for Range<usize> {
    fn from(span: Span) -> Self {
        span.start..span.end
    }
}

impl Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.start, self.end)
    }
}

/// An event emitted while streaming the output of a backend [`Program`](crate::Program).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Event<N: Display + Hash> {
    /// Entered a named rule at the given byte offset.
    Enter { rule: N, location: Location },
    /// Exited a named rule covering the given byte span.
    Exit { rule: N, span: Span },
    /// Matched a terminal/leaf token covering the given byte span.
    Token { span: Span },
}

impl<N: Display + Hash> Event<N> {
    /// Returns the rule name associated with this event, if it is an `Enter` or `Exit`.
    pub fn rule(&self) -> Option<&N> {
        match self {
            Event::Enter { rule, .. } | Event::Exit { rule, .. } => Some(rule),
            Event::Token { .. } => None,
        }
    }

    /// Returns the byte span associated with this event, if it is an `Exit` or `Token`.
    pub fn span(&self) -> Option<Span> {
        match self {
            Event::Enter { .. } => None,
            Event::Exit { span, .. } | Event::Token { span } => Some(*span),
        }
    }
}

impl<N: Display + Hash> Display for Event<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Event::Enter { rule, location } => write!(f, "enter {rule} @{location}"),
            Event::Exit { rule, span } => write!(f, "exit {rule} [{span}]"),
            Event::Token { span } => write!(f, "token [{span}]"),
        }
    }
}

/// A fallible iterator of span and rule enter/exit [`Event`]s produced by a backend
/// [`Program`](crate::Program).
pub trait ProgramOutput<N: Display + Hash>:
    Iterator<Item = Result<Event<N>, Self::Error>>
{
    /// Error type yielded if parsing or streaming fails.
    type Error;

    /// Consumes this event stream and materializes it into a [`Tree`].
    fn into_tree(self) -> Result<Tree<N>, TreeError<N, Self::Error>>
    where
        Self: Sized,
        N: Eq,
    {
        Tree::from_output(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn collect_events<N: Display + Hash, O: ProgramOutput<N>>(
        output: O,
    ) -> Result<Vec<Event<N>>, O::Error> {
        output.collect()
    }

    #[test]
    fn span_conversions_and_slicing() {
        let span = Span::from(2..5);
        assert_eq!(span, Span::new(2, 5));
        assert_eq!(span.len(), 3);
        assert!(!span.is_empty());
        assert_eq!(Range::from(span), 2..5);
        assert_eq!(span.to_string(), "2..5");
        assert_eq!(span.slice_str("abcdef"), Some("cde"));
        assert_eq!(span.slice_bytes(b"abcdef"), Some(&b"cde"[..]));

        let empty = Span::new(4, 4);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn program_output_streams_enter_token_exit_events() {
        let output = MockOutput {
            events: vec![
                Ok(Event::Enter {
                    rule: "ident",
                    location: 0,
                }),
                Ok(Event::Token {
                    span: Span::new(0, 3),
                }),
                Ok(Event::Exit {
                    rule: "ident",
                    span: Span::new(0, 3),
                }),
            ]
            .into_iter(),
        };

        let events = collect_events(output).expect("valid stream");
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].rule(), Some(&"ident"));
        assert_eq!(events[0].span(), None);
        assert_eq!(events[0].to_string(), "enter ident @0");
        assert_eq!(events[1].rule(), None);
        assert_eq!(events[1].span(), Some(Span::new(0, 3)));
        assert_eq!(events[1].to_string(), "token [0..3]");
        assert_eq!(events[2].rule(), Some(&"ident"));
        assert_eq!(events[2].span(), Some(Span::new(0, 3)));
        assert_eq!(events[2].to_string(), "exit ident [0..3]");
    }

    #[test]
    fn program_output_propagates_stream_errors() {
        let output = MockOutput {
            events: vec![
                Ok(Event::Enter {
                    rule: "expr",
                    location: 0,
                }),
                Err("unexpected eof"),
            ]
            .into_iter(),
        };

        let err = collect_events(output).unwrap_err();
        assert_eq!(err, "unexpected eof");
    }
}
