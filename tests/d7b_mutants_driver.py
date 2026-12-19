"""Replay the original d7b mutants and all fix rounds in isolated copies."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
rec = 'scripts/proof_record.py'
sel = 'scripts/proof_select_measured.py'
hook = 'scripts/proof_recorder/sitecustomize.py'
# Module, targeted test, mutation description, old bytes, new bytes.
cases = [
(rec,'live_bootstrap_direct_delayed_cached_and_data','drop compile hints','"open": 0, "import": 1, "compile": 1,','"open": 0, "import": 1,'),
(rec,'kernel_native_and_descriptor_io','discard mapped descriptor paths','accesses.append((mapped, mapped))','pass'),
(hook,'live_cpu_native_and_sqlite_workload','drop SQLite audit hints','"sqlite3.connect": 0,',''),
(rec,'traces_fork_nested_shell_and_exec','omit exec image count','"exec_images": sum(map(len, execs.values()))','"exec_images": len(execs)'),
(rec,'kernel_detects_sanitized_python_child','allow Python without handshake','if python_image(image) and len(registrations_here) != 1:','if False and python_image(image) and len(registrations_here) != 1:'),
(rec,'partial_kernel_log_blocks_recorder','ignore fork children absent from trace','(pids | parents.keys()) != exits.keys()','pids != exits.keys()'),
(rec,'lost_event_blocks_recorder','ignore audit event tally','if ended and body.pop() != ["end", len(body)]:','if ended and body.pop() != ["end", len(body)] and False:'),
(rec,'unknown_inherited_mmap_blocks_recorder','accept unknown mmap descriptors','if mapped is None:\n                    raise','if mapped is None:\n                    continue\n                    raise'),
(rec,'alias_retarget_during_trace_blocks_recorder','drop kernel and snapshot cross-check','if actual and actual.split("/")[0] != ".git" and name != actual:', 'if False and actual and actual.split("/")[0] != ".git" and name != actual:'),
(rec,'timeout_is_explicit_and_kills_session','misclassify timeout','result = Outcome("timeout")','result = Outcome("unparsed")'),
(rec,'concurrent_spools_are_identity_bound','ignore audit copy identity','or tuple(start[1:4]) != context','or False'),
(rec,'publish_is_all_or_nothing_and_invocation_keyed','allow partial inventory','eligible = expected == results.keys()','eligible = True'),
(sel,'new_only_red_escalates','ignore failures added to green BASE','elif a.status != b.status or a.failures != b.failures:','elif a.status == "red" and (a.status != b.status or a.failures != b.failures):'),
(sel,'listed_identical_red_is_main_red','ignore known reds','elif baseline and baseline == listed_signature(b, approved):','elif False:'),
(sel,'listed_red_with_different_new_name_or_message_escalates','compare failure cardinality only','a.failures != b.failures:', 'len(a.failures) != len(b.failures):'),
(sel,'unlisted_identical_red_escalates_and_notifies_owner','omit owner notice','notices.append({"message": notice, "failures": b.failures})','pass'),
(sel,'map_count_mismatch_escalates','ignore map count','count is not None and (a.count != count or b.count != count)','False and (a.count != count or b.count != count)'),
(sel,'pair_count_mismatch_escalates_without_map_count','ignore paired count drift','if a.count != b.count or a.skipped != b.skipped:','if a.skipped != b.skipped:'),
(sel,'hang_escalates','accept timeout without comparison','reasons.append(f"{key}: unexpected BASE/NEW status ({a.status}, {b.status})")','pass'),
(sel,'new_test_runs_in_both_and_base_missing_is_recorded','remove added-test exception','and new_test(name) and candidates == {name}:','and not new_test(name) and candidates == {name}:'),
(sel,'new_config_initializer_and_non_test_modules_are_full','allow new module without policy result','full.append(f"{name}: new Python module")','pass'),
(sel,'docs_master_and_mixed_packages_use_largest_policy','send Markdown through the map','elif name.startswith("docs/") and name.endswith(".md"):','elif False:'),
(sel,'all_shared_and_hub_cases_and_rename_old_side','omit hub and shared path policy','policy = path_reasons(sorted(candidates))','policy = []'),
(sel,'symlink_target_retarget_and_old_deletion_lookup','discard resolved alias information','candidates.update([target, *aliases])','pass'),
(sel,'escaping_alias_cannot_get_narrow','ignore unresolved snapshot aliases','full.append(str(exc))','pass'),
(sel,'missing_map_entry_independently_forces_full','treat map miss as empty selection','full.append(f"{name}: absent from measured map")','pass'),
(sel,'package_exact_paths_keep_ignored_mode_and_bad_inventory','ignore declared package paths','if not changes or specification["paths"] != changes:','if not changes:'),
(sel,'hidden_index_flags_block_snapshot','ignore hidden index flags','if not row.startswith(b"H "):','if not row[:1].isalpha():'),
(sel,'invalid_core_rows_are_rejected','ignore malformed core entries','raise EvidenceError(f"invalid core-list row: {line}")','continue'),
(sel,'map_provenance_rejects_stale_partial_or_altered_artifacts','ignore periodic refresh','not 0 <= trust["code_landings"] < 3','not 0 <= trust["code_landings"] <= 3'),
(rec,'script_contract_requires_all_named_failures','allow incomplete failure rows','failed != len(failures)','False'),
(sel,'runner_materializes_docs_and_executes_clean_copies','run the full inventory for a narrow proof','actual = planned if narrow else full_suite_keys','actual = full_suite_keys'),
]
# The first mutation is in sitecustomize, where audit events are emitted.
cases[0] = (hook, *cases[0][1:])
red_data = "scripts/proof_main_reds.json"
attack = "tests/attack_s387a/test_s387a_attacks.py"
core_record = "docs/drafts/d7b_measured_selection_20261214/attack_inputs/D7B_CORE_REDS_FROM_D2.txt"
fix_cases = [
    (rec, "fixture_device_open", "reject nested device metadata",
     r"(?:<(?:char|block) \d+:\d+>)?", ""),
    (rec, "fixture_tmpfile_open", "reject anonymous tmpfile",
     "if anonymous:", "if False and anonymous:"),
    (rec, "fixture_cwd_open", "discard proof root resolution",
     'if name.split("/")[0] == ".git":', 'if name == "." or name.split("/")[0] == ".git":'),
    (rec, "fixture_one_test_pytest_recording", "omit reconciled dependencies",
     '"dependencies": access_set(root, tracked, accesses)', '"dependencies": []'),
    (red_data, attack + "::test_break_b3_seeded_registry_entry_matches_current_failure_text",
     "restore stale registry text", " (the code commit descends from W3)", ""),
    (red_data, attack + "::test_break_b4_admission_stall_red_is_on_the_main_red_list",
     "change admission-stall message", "added ['validate_skip_delivery'] removed []", "changed"),
    (rec, "listed_red_script_twin_allows_only_its_exact_failure", "require a green script twin",
     "and counterpart in checked)", 'and counterpart in checked and results[counterpart][0].status == "pass")'),
    (sel, "attack_old_runs_when_new_helper_shadows_its_import", "treat added helpers as tests",
     'and (path.name.startswith("test_") or path.name.endswith("_test.py"))', "and True"),
    (sel, "attack_old_runs_when_new_helper_shadows_its_import", "ignore measured helpers in attack directories",
     'lookup.setdefault(name, set()).add(key)',
     'if not name.startswith("tests/attack_"):\n                        lookup.setdefault(name, set()).add(key)'),
    (rec, "tests/test_proof_select_measured.py::test_d2_core_reds_match_both_copies_after_root_normalization",
     "compare raw copy-specific messages", "if pytest_temp is not None:", "if False:"),
    (rec, "tests/test_proof_select_measured.py::test_d2_core_reds_match_both_copies_after_root_normalization",
     "compare pytest diagnostic as part of the assertion message",
     "if check == BENCHING_CHECK:\n        # Pytest", "if False:\n        # Pytest"),
    (sel, "copy_root_normalization_preserves_different_messages", "accept changed normalized messages",
     "if a.status != b.status or a.failures != b.failures:", "if a.status != b.status:"),
]
cases.extend(fix_cases)
reattack = "tests/attack_s389a/test_s389a_attacks.py"
b164 = "tests/test_proof_select_measured.py::test_b164_matches_both_verbatim_d2_tails_and_escalates_similar_reds"
cases.extend([
    (sel, "listed_base_g3_red_cleared_in_new_is_improvement", "reject a listed BASE red cleared in NEW",
     'if baseline and b.status == "pass":', 'if False:'),
    (red_data, reattack + "::test_break_b4b_listed_admission_stall_message_matches_the_real_script_output",
     "omit the real failure class prefix", "Fail: added ['validate_skip_delivery']", "added ['validate_skip_delivery']"),
    (sel, reattack + "::test_break_b6b_test_named_helper_that_shadows_an_existing_import_selects_that_suite",
     "assume every added test filename is safe", "if PurePosixPath(name).stem in old_modules:", "if False:"),
    (rec, "tests/test_proof_select_measured.py::test_traced_timeout_is_unrecorded_and_forces_full",
     "accept a timeout as recordable", '{"missing", "timeout", "unparsed"}', '{"missing", "unparsed"}'),
    (rec, b164, "drop the gate-name check", "check == rule[0] and (", "("),
    (rec, b164, "allow the temp placeholder to absorb any absolute path",
     're.escape(str(script_temp))', '""'),
    (rec, b164, "match only the prefix of the recorded tail",
     'message.endswith(" " + rule[1])', '(" " + rule[1].split(";", 1)[0]) in message'),
])
cases.extend([
    (rec, "tests/test_proof_select_measured.py::test_step0_undo_hint_keeps_every_component_after_the_random_temp_dir",
     "F1: absorb every descendant of the invocation temp root",
     r'/step0_trse_repair_[a-z0-9_]{8}(?=/)', r'(?:/(?!\.{1,2}(?:/|$))[\w.-]+)+\Z'),
    (rec, "tests/test_proof_select_measured.py::test_step0_compares_continuation_lines_of_a_listed_gate",
     "F2: drop Step 0 gate continuations",
     r'((?:\n(?!  \[(?:PASS |FAIL |ERROR)\] ).*)*)', r'()'),
    (sel, "listed_step0_gate_removed_forces_full_even_when_total_matches",
     "F3: allow a removed listed gate to count as an improvement",
     "if removed:", "if False:"),
    (rec, "tests/test_proof_select_measured.py::test_added_new_failure_after_a_listed_red_forces_full",
     "M6: drop the failure-count equality in listed_signature (zip truncates)",
     "if len(signature) == len(outcome.failures) and all(", "if all("),
    (sel, "load_map_rejects_false_eligibility_even_when_artifacts_and_trust_match",
     "M4: accept a map whose eligible flag is false",
     'or model["eligible"] is not True', ''),
    (sel, "added_test_whose_stem_shadows_a_base_package_forces_full",
     "M3: ignore package (directory) names when finding shadows",
     "old_modules.update(path.parts[:-1])", "pass"),
])

files = [rec, sel, hook, 'scripts/proof_select.py', 'scripts/proof_main_reds.json',
         'tests/test_proof_record.py', 'tests/test_proof_select_measured.py', attack, reattack, core_record]

def run(case, work):
    index, (module, name, description, old, new) = case
    tree = work / f'{index:02d}'
    for path in files:
        dest = tree / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, dest)
    changed = tree / module
    source = changed.read_text()
    if source.count(old) != 1:
        raise ValueError((index, old, source.count(old)))
    changed.write_text(source.replace(old, new, 1))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    test = name if "::" in name else (
        "tests/test_proof_select_measured.py" if module == sel else "tests/test_proof_record.py"
    ) + "::test_" + name
    red = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', test],
                         cwd=tree, env=env, capture_output=True, text=True)
    (tree / 'red.log').write_text(red.stdout + red.stderr)
    changed.write_text(source)
    green = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', test],
                           cwd=tree, env=env, capture_output=True, text=True)
    (tree / 'green.log').write_text(green.stdout + green.stderr)
    return [index, module, test, description, red.returncode, red.stdout.strip().splitlines()[-1],
            green.returncode, green.stdout.strip().splitlines()[-1], str(tree)]

def main():
    work = Path(tempfile.mkdtemp(prefix="d7b-mutants-"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda case: run(case, work), enumerate(cases, 1)))
    for row in rows:
        print(json.dumps(row))
    return int(not all(row[4] == 1 and "1 failed" in row[5] and
                       row[6] == 0 and "1 passed" in row[7] for row in rows))


if __name__ == "__main__":
    sys.exit(main())
