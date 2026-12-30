//! Headless NSH E2E test verifying `examples/openoppai-lab` through the real NSH JS engine.

use std::path::{Path, PathBuf};

use nsh_testing::{TestRun, TestStatus, compiler, run_file};

fn example_src_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join(name)
}

fn copy_example_sources(example_name: &str, dest_dir: &Path) {
    let src_dir = example_src_dir(example_name);
    std::fs::create_dir_all(dest_dir).expect("create staged example dir");
    for filename in [
        "nsh.json",
        "tsconfig.json",
        "App.tsx",
        "App.test.tsx",
        "camera-host.js",
    ] {
        let src = src_dir.join(filename);
        let dst = dest_dir.join(filename);
        std::fs::copy(&src, &dst)
            .unwrap_or_else(|err| panic!("copy '{}' -> '{}': {err}", src.display(), dst.display()));
    }
}

#[test]
fn example_openoppai_lab_runs_headless_end_to_end() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("openoppai-lab");
    let work_dir = tmp.path().join("work");
    copy_example_sources("openoppai-lab", &app_dir);

    let ui_sets = vec![nsh_base::registry(), nsh_openoppai::registry()];
    let run = TestRun {
        ui_sets: ui_sets.clone(),
        compile: compiler(ui_sets),
        work_dir,
        filters: Vec::new(),
        only_tests: None,
        bail: None,
        retry: 0,
        trace: None,
        host: None,
        target: None,
        page_host: None,
    };

    let results = run_file(&run, &app_dir.join("App.test.tsx"), &mut |_| {})
        .unwrap_or_else(|err| panic!("run example test in '{}': {err:?}", app_dir.display()));
    assert!(!results.is_empty(), "expected at least one test in '{}'", app_dir.display());
    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(
        failures.is_empty(),
        "example '{}' test(s) failed:\n{failures:#?}",
        app_dir.display()
    );
}
