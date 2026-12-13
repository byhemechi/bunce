#[path = "../tests/common/fluent.rs"]
mod fluent;

use std::fs;
use std::hint::black_box;
use std::path::Path;

#[cfg(feature = "cranelift")]
use bunce::JitProgram;
use bunce::{Interpreter, Program, ProgramOutput};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fluent::{FluentRule, build_fluent_parser_set};

const RESOURCE_FILES: &[&str] = &["simple.ftl", "menubar.ftl", "preferences.ftl"];
const CONTEXT_DIRS: &[&str] = &["browser", "preferences"];

fn load_resources() -> Vec<(&'static str, Vec<u8>)> {
    RESOURCE_FILES
        .iter()
        .map(|&name| {
            let path = Path::new("benches/fluent").join(name);
            let bytes = fs::read(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            (name, bytes)
        })
        .collect()
}

fn load_contexts() -> Vec<(&'static str, Vec<Vec<u8>>)> {
    CONTEXT_DIRS
        .iter()
        .map(|&ctx_name| {
            let dir = Path::new("benches/fluent/contexts").join(ctx_name);
            let mut entries: Vec<_> = fs::read_dir(&dir)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
                .map(|res| res.expect("dir entry").path())
                .filter(|p| p.extension().is_some_and(|ext| ext == "ftl"))
                .collect();
            entries.sort();

            let files = entries
                .into_iter()
                .map(|path| {
                    fs::read(&path)
                        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
                })
                .collect();
            (ctx_name, files)
        })
        .collect()
}

fn bench_parse_resource(c: &mut Criterion) {
    let resources = load_resources();
    let interp: Interpreter<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should compile for interpreter");

    #[cfg(feature = "cranelift")]
    let jit: JitProgram<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should JIT-compile");

    let mut events_group = c.benchmark_group("parse_resource");
    for (name, bytes) in &resources {
        events_group.throughput(Throughput::Bytes(bytes.len() as u64));

        events_group.bench_with_input(
            BenchmarkId::new("interpreter", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let count = interp.run(black_box(data)).count();
                    black_box(count)
                });
            },
        );

        #[cfg(feature = "cranelift")]
        events_group.bench_with_input(
            BenchmarkId::new("cranelift_jit", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let count = jit.run(black_box(data)).count();
                    black_box(count)
                });
            },
        );
    }
    events_group.finish();

    let mut tree_group = c.benchmark_group("parse_resource_tree");
    for (name, bytes) in &resources {
        tree_group.throughput(Throughput::Bytes(bytes.len() as u64));

        tree_group.bench_with_input(
            BenchmarkId::new("interpreter", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let tree = interp
                        .run(black_box(data))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree)
                });
            },
        );

        #[cfg(feature = "cranelift")]
        tree_group.bench_with_input(
            BenchmarkId::new("cranelift_jit", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let tree = jit
                        .run(black_box(data))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree)
                });
            },
        );
    }
    tree_group.finish();
}

fn bench_parse_ctx(c: &mut Criterion) {
    let contexts = load_contexts();
    let interp: Interpreter<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should compile for interpreter");

    #[cfg(feature = "cranelift")]
    let jit: JitProgram<FluentRule> = build_fluent_parser_set()
        .into_program()
        .expect("Fluent grammar should JIT-compile");

    let mut events_group = c.benchmark_group("parse_ctx");
    for (name, files) in &contexts {
        let total_bytes: usize = files.iter().map(Vec::len).sum();
        events_group.throughput(Throughput::Bytes(total_bytes as u64));

        events_group.bench_with_input(BenchmarkId::new("interpreter", name), files, |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += interp.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        });

        #[cfg(feature = "cranelift")]
        events_group.bench_with_input(BenchmarkId::new("cranelift_jit", name), files, |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += jit.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        });
    }
    events_group.finish();

    let mut tree_group = c.benchmark_group("parse_ctx_tree");
    for (name, files) in &contexts {
        let total_bytes: usize = files.iter().map(Vec::len).sum();
        tree_group.throughput(Throughput::Bytes(total_bytes as u64));

        tree_group.bench_with_input(BenchmarkId::new("interpreter", name), files, |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = interp
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        });

        #[cfg(feature = "cranelift")]
        tree_group.bench_with_input(BenchmarkId::new("cranelift_jit", name), files, |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = jit
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        });
    }
    tree_group.finish();
}

fn bench_compile_fluent(c: &mut Criterion) {
    let mut group = c.benchmark_group("compile_fluent");
    let parser_set = build_fluent_parser_set();

    group.bench_function("interpreter", |b| {
        b.iter(|| {
            let program: Interpreter<FluentRule> = black_box(parser_set.clone())
                .into_program()
                .expect("valid grammar");
            black_box(program)
        });
    });

    #[cfg(feature = "cranelift")]
    group.bench_function("cranelift_jit", |b| {
        b.iter(|| {
            let program: JitProgram<FluentRule> = black_box(parser_set.clone())
                .into_program()
                .expect("valid grammar");
            black_box(program)
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_parse_resource,
    bench_parse_ctx,
    bench_compile_fluent
);
criterion_main!(benches);
