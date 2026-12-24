NOT KILLED: 12 (each a named limit, part 4)

# Every fault round 2's runner killed, and what kills it now (s673a, corrected by s695a, 2026-12-23)

**96 faults killed now: 65 in part 1, 31 in part 2.** 12 cases that round 2's runner killed are **not killed**: three ways of waiting, each at four places. Part 4 names each as a limit, with its reason.
This is every fault we know of, not a proof that there is no other: the first form of this list missed one (s684a, GAP 1).

"Now" is this package's runner (75 rows) on the final test files. The module is the same in both, `c20c8d18...`. A name is the test that the runner credits: the first to go red.
Logs named `restore2/...` are s673a's (`docs/drafts/transport_r3_restore2_20261223/`) and `attack3/...` are s684a's (`docs/drafts/transport_r3_attack3_20261223/`); the others are in this folder.

## 1. The rows of round 2's own runner

66 rows; row 55 is the declared equivalent and was never a kill. The row texts of 1 to 66 are identical in both runners (compared).
Round 2 column: s673a's run of that runner on round 2's files, `restore2/logs/r2_runner_all.txt` (s673a); its own record gives the same total, 65 killed and row 55 declared (`READY_s591a.md:76`). Now: `logs/runner_all.txt`.

| Row | Fault | Round 2 killed it by | Now |
|---|---|---|---|
| 1 | ignore Retry-After | `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` | killed now by `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` |
| 2 | exceed the run cap | `main:TestRule5Caps.test_retries_and_redirects_count_even_when_cap_checked_later` | killed now by `main:TestRule5Caps.test_retries_and_redirects_count_even_when_cap_checked_later` |
| 3 | exceed the host cap | `main:TestRule5Caps.test_host_cap_exact_boundary_blocks_host_while_other_host_works` | killed now by `main:TestRule5Caps.test_host_cap_exact_boundary_blocks_host_while_other_host_works` |
| 4 | fetch a page that is not listed | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` | killed now by `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| 5 | drop the timeout argument | `main:TestRule14HttpsSender.test_https_sender_method_headers_timeout_tls_and_close_on_success` | killed now by `main:TestRule14HttpsSender.test_https_sender_method_headers_timeout_tls_and_close_on_success` |
| 6 | retry a 404 | `main:TestRule10Success200Only.test_only_status_200_succeeds_others_return_bad_status` | killed now by `main:TestRule10Success200Only.test_only_status_200_succeeds_others_return_bad_status` |
| 7 | skip robots.txt | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` | killed now by `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| 8 | certificate check off | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| 9 | send POST | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` | killed now by `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| 10 | leave retries out of the cap | `main:TestRule5Caps.test_host_cap_exact_boundary_blocks_host_while_other_host_works` | killed now by `main:TestRule5Caps.test_host_cap_exact_boundary_blocks_host_while_other_host_works` |
| 11 | leave redirects out of the cap | `main:TestRule5Caps.test_retries_and_redirects_count_even_when_cap_checked_later` | killed now by `main:TestRule5Caps.test_retries_and_redirects_count_even_when_cap_checked_later` |
| 12 | fetch with no cap set | `main:TestRound1FixesAndRules.test_c06_fetch_run_constructor_validates_directly` | killed now by `main:TestRound1FixesAndRules.test_c06_fetch_run_constructor_validates_directly` |
| 13 | fetch with no timeout set | `main:TestRule1And2SettingsAndOpenFetchRun.test_missing_cap_or_timeout_fails_with_code_and_calls_nothing` | killed now by `main:TestRule1And2SettingsAndOpenFetchRun.test_missing_cap_or_timeout_fails_with_code_and_calls_nothing` |
| 14 | drop the gap | `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` | killed now by `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` |
| 15 | follow a redirect without the list check | `main:TestRound1FixesAndRules.test_c10_relative_single_slash_redirects` | killed now by `main:TestRound1FixesAndRules.test_c10_relative_single_slash_redirects` |
| 16 | read an unreadable robots file as "no robots file" | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` | killed now by `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| 17 | put the sender's exception text in FetchError | `main:TestRound1FixesAndRules.test_c12_body_cuts_short_body_and_tls_boundaries` | killed now by `main:TestRound1FixesAndRules.test_c12_body_cuts_short_body_and_tls_boundaries` |
| 18 | no backoff ceiling | `main:TestRule6RetriesAndBackoff.test_backoff_ceiling_reached` | killed now by `main:TestRule6RetriesAndBackoff.test_backoff_ceiling_reached` |
| 19 | ask a closed host again | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` | killed now by `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| 20 | let a connection through the tripwire | `main:TestNetworkTripwire.test_01_tripwire_trips_on_all_socket_primitives` | killed now by `main:TestNetworkTripwire.test_01_tripwire_trips_on_all_socket_primitives` |
| 21 | redirect into a closed host | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` | killed now by `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| 22 | dispatch time set to end time | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` | killed now by `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| 23 | robots checked for '*' | `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` | killed now by `main:TestRound1FixesAndRules.test_c13_and_attack_survivor_killers` |
| 24 | robots loop not detected | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` | killed now by `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| 25 | change 1: robots redirect to listed page re-reads robots | `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` | killed now by `main:TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop` |
| 26 | change 2: Retry-After takes first valid header instead of longest | `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` | killed now by `main:TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers` |
| 27 | change 3: unexpected send error mapped to CONNECTION_ERROR | `main:TestRound1FixesAndRules.test_c03_unexpected_send_errors_malformed_response_and_base_exceptions` | killed now by `main:TestRound1FixesAndRules.test_c03_unexpected_send_errors_malformed_response_and_base_exceptions` |
| 28 | change 4: robots decoded without BOM strip | `main:TestRound1FixesAndRules.test_c04_robots_utf8_bom_stripped_and_invalid_utf8_refused` | killed now by `main:TestRound1FixesAndRules.test_c04_robots_utf8_bom_stripped_and_invalid_utf8_refused` |
| 29 | change 5: HttpsSender leaks unexpected read error text | `main:TestRound1FixesAndRules.test_c05_https_sender_maps_unexpected_exceptions_and_always_closes` | killed now by `main:TestRound1FixesAndRules.test_c05_https_sender_maps_unexpected_exceptions_and_always_closes` |
| 30 | change 6: FetchRun constructor skips settings validation | `main:TestRound1FixesAndRules.test_c06_fetch_run_constructor_validates_directly` | killed now by `main:TestRound1FixesAndRules.test_c06_fetch_run_constructor_validates_directly` |
| 31 | change 7: host without a dot accepted | `main:TestRound1FixesAndRules.test_c07_hosts_dot_and_inet_aton_checked_without_socket` | killed now by `main:TestRound1FixesAndRules.test_c07_hosts_dot_and_inet_aton_checked_without_socket` |
| 32 | change 8: stuck monotonic clock ignored in wait loop | `main:TestRound1FixesAndRules.test_c08_wait_loop_rechecks_clock_and_stops_on_clock_stuck` | killed now by `main:TestRound1FixesAndRules.test_c08_wait_loop_rechecks_clock_and_stops_on_clock_stuck` |
| 33 | change 9: HttpsSender omits body size cap check | `main:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits` | killed now by `main:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits` |
| 34 | change 10: single-slash relative redirect refused | `main:TestRound1FixesAndRules.test_c10_relative_single_slash_redirects` | killed now by `main:TestRound1FixesAndRules.test_c10_relative_single_slash_redirects` |
| 35 | change 11: Crawl-delay over limit accepted | `main:TestRound1FixesAndRules.test_c11_crawl_delay_honoured_up_to_limit_and_over_limit_closes_host` | killed now by `main:TestRound1FixesAndRules.test_c11_crawl_delay_honoured_up_to_limit_and_over_limit_closes_host` |
| 36 | change 12: short body with Content-Length accepted as complete | `main:TestRound1FixesAndRules.test_c12_body_cuts_short_body_and_tls_boundaries` | killed now by `main:TestRound1FixesAndRules.test_c12_body_cuts_short_body_and_tls_boundaries` |
| 37 | s545a C9: FetchRun skips body size re-check | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` | killed now by `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| 38 | s545a X03: negative bytes_received accepted | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` | killed now by `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| 39 | s545a X15: redirect hops not added to seen | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` | killed now by `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| 40 | s545a X19: later longer Retry-After not kept | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` | killed now by `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| 41 | s545a X24: robotparser ValueError escapes | `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` | killed now by `main:TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers` |
| 42 | r2 change 1: socket reader omits deadline check | `main:TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary` | killed now by `main:TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary` |
| 43 | r2 change 1b: socket timeout not capped to remaining deadline | `main:TestRound2FixesAndRules.test_r2_c01_every_socket_read_timed_and_timeout_capped` | killed now by `main:TestRound2FixesAndRules.test_r2_c01_every_socket_read_timed_and_timeout_capped` |
| 44 | r2 change 2: socket reader omits wire byte limit | `main:TestRound2FixesAndRules.test_r2_c02_wire_bytes_counted_with_overhead_allowance` | killed now by `main:TestRound2FixesAndRules.test_r2_c02_wire_bytes_counted_with_overhead_allowance` |
| 45 | r2 change 3: FetchRun omits post-send deadline check | `main:TestRound2FixesAndRules.test_r2_c03_fetchrun_deadline_checked_for_any_sender` | killed now by `main:TestRound2FixesAndRules.test_r2_c03_fetchrun_deadline_checked_for_any_sender` |
| 46 | r2 change 4a: Crawl-delay takes last value instead of longest | `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` | killed now by `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` |
| 47 | r2 change 4b: malformed Crawl-delay ignored instead of ROBOTS_UNREADABLE | `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` | killed now by `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` |
| 48 | r2 change 4c: decimal Crawl-delay rejected | `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` | killed now by `main:TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups` |
| 49 | r2 change 5: TLS suppress_ragged_eofs left True | `main:TestRound2FixesAndRules.test_r2_c05_tls_cut_vs_proper_close_on_lengthless_body` | killed now by `main:TestRound2FixesAndRules.test_r2_c05_tls_cut_vs_proper_close_on_lengthless_body` |
| 50 | r2 change 6: broken run allowed to continue | `main:TestRound2FixesAndRules.test_r2_c06_run_broken_on_clock_sleep_or_record_fault` | killed now by `main:TestRound2FixesAndRules.test_r2_c06_run_broken_on_clock_sleep_or_record_fault` |
| 51 | r2 change 6b: clock/record fault in send ignored instead of RUN_BROKEN | `main:TestRound2FixesAndRules.test_r2_c06_run_broken_on_clock_sleep_or_record_fault` | killed now by `main:TestRound2FixesAndRules.test_r2_c06_run_broken_on_clock_sleep_or_record_fault` |
| 52 | r2 change 7a (N1): last body piece retained in frame | `main:TestRound2FixesAndRules.test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path` | killed now by `main:TestRound2FixesAndRules.test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path` |
| 53 | r2 change 7b (N4): backslash accepted in listed path | `main:TestRound2FixesAndRules.test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path` | killed now by `main:TestRound2FixesAndRules.test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path` |
| 54 | r3 G1: lookup wait omits deadline bound | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| 56 | r3 G4 (M38): robots group not ended on Allow/Disallow/Request-rate | `main:TestRound3FixesAndRules.test_r3_g4_m38_robots_group_boundary` | killed now by `main:TestRound3FixesAndRules.test_r3_g4_m38_robots_group_boundary` |
| 57 | r3 G4 (#42/M01 recheck): socket reader omits pre-read deadline check | `main:TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary` | killed now by `main:TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary` |
| 58 | r5 R5.1 (was r4 R1): step-1 unquote omitted (encoded-separator refusal removed) | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` | killed now by `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| 59 | r4 R2: malformed robots raise moved back inside except ValueError | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_malformed_robots_rule_has_no_context_or_marker_and_closes_host` | killed now by `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_malformed_robots_rule_has_no_context_or_marker_and_closes_host` |
| 60 | r5 R5.1 (was r4 R1b): step-1 check omits lowercase hex digits | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` | killed now by `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| 61 | r5 R5.1 (was r4 R1c): step-1 check omits query and percent delimiters | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` | killed now by `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| 62 | r4 R2b: _TimedCountingRawReader raises SendDeadlineExceeded inside except | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` | killed now by `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` |
| 63 | r5 R5.1: step-1 rule check removed | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` | killed now by `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| 64 | r5 R5.1: step-1 rule replaced by round-4 list of eight | `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` | killed now by `main:TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused` |
| 65 | r5 R5.1: step-1 computed without re-parse (unquote only) | `main:TestRound5Step1PathRuleAndProperty.test_r5_r51_fixed_refused_and_accepted_cases_with_real_reader_and_wire` | killed now by `main:TestRound5Step1PathRuleAndProperty.test_r5_r51_fixed_refused_and_accepted_cases_with_real_reader_and_wire` |
| 66 | r5 R5.3: X24 check catch widened back to Exception | `main:TestRound5Step1PathRuleAndProperty.test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror` | killed now by `main:TestRound5Step1PathRuleAndProperty.test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror` |

## 2. Faults that the attacks and checks added to round 2's runner

Taken from the records of s645a, s653a, s655a, s664a (as quoted by s665a) and s665a, and from the R3 request's limits. Each was added as the last row and run through both runners.
The first 22 rows' round 2 column is s673a's run (`restore2/logs/recorded.txt`). The last 9 rows were added by s695a: round 2 for the four time-limit rows is s695a's run (`logs/cases.txt`), for the other five s684a's (`attack3/logs/extras.txt`).
"Now": s695a planted all 31, and every row of part 1 and rows 67 to 75, in a copy of the final files and ran only the named test: each one red (`logs/direct.txt`).

| Fault (who recorded it) | Round 2 killed it by | Now |
|---|---|---|
| lookup: sleep 2 s after the wait ran out (s645a, s655a, s665a) | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` |
| lookup: a second wait of 2 s (s645a) | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` |
| lookup: wait 2 s too long (s645a) | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` |
| every deadline stop 2 s late (s645a) | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` |
| wait 2 s after connect, before the handshake (s664a, s665a) | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` |
| handshake limit 2 s too long (R3 request, limits) | `main:TestRule14HttpsSender.test_https_sender_method_headers_timeout_tls_and_close_on_success` | killed now by `main:TestRule14HttpsSender.test_https_sender_method_headers_timeout_tls_and_close_on_success` |
| handshake stop 2 s late by sleep (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| body stop 2 s late by sleep (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` |
| handshake stop 2 s late by Event.wait (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| body stop 2 s late by Event.wait (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` |
| handshake stop 2 s late by select (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| body stop 2 s late by select (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` |
| handshake stop 2 s late by thread join (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| body stop 2 s late by thread join (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` |
| handshake stop 2 s late by lock acquire (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| body stop 2 s late by lock acquire (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` |
| handshake stop 2 s late by subprocess (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| body stop 2 s late by subprocess (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` |
| handshake stop 2 s late by busy loop (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| handshake stop 2 s late by with lock: (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` |
| body stop 2 s late by with lock: (s645a/s655a/s665a) | `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | killed now by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` |
| handshake stop late by 'with lock:' alone, timer started early (s665a purelock) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` |
| socket time limit 2 s too long, set in `_connect_with_timeout` (s684a GAP 1) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| socket time limit raised by 2 s just before the handshake (s684a GAP 1) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| no socket time limit, `None` set in `_connect_with_timeout` (s695a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| no socket time limit, `None` set just before the handshake (s695a) | `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | killed now by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` |
| lookup: joins the lookup thread for 2 s after the cut-off (s684a) | `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` |
| `_read_via` raises in the handler (s579a own a) | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` | killed now by `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` |
| buffered `readinto` raises in the handler (s579a own b) | `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` | killed now by `main:TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except` |
| encoded backslash not refused (s579a own c) | `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` | killed now by `main:TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines` |
| only the first escape in a path is checked (s579a own d) | `main:TestRound5Step1PathRuleAndProperty.test_r5_r52_property_5000_random_paths_against_real_reader_and_wire` | killed now by `main:TestRound5Step1PathRuleAndProperty.test_r5_r52_property_5000_random_paths_against_real_reader_and_wire` |

The two rows "socket time limit 2 s too long" and "raised by 2 s" are the runner's rows 74 and 75. The first form of this list left them out, and nothing in the runner killed them then.

The `with lock:` rows are caught because the planted code takes the lock with `acquire()` first, which the check sees. The wait in `with` itself is not seen; see part 4.

## 3. Recorded faults that round 2's runner did not call a kill

Both runners stop with rc 1 and `PROBLEM`, so neither lets them through (s673a's runs; not repeated on the final files). They are not counted above.

| Fault | Round 2's runner | Now |
|---|---|---|
| wait 2.5 s after the headers (s665a) | PROBLEM, runner rc 1: (main:TIMEOUT:child timed out) | PROBLEM, runner rc 1: (main:TIMEOUT:child timed out) |
| wait 2 s in the body loop near the deadline (s665a) | PROBLEM, runner rc 1: (main:TEST_ERROR:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits (clean_replay=PASS)) | PROBLEM, runner rc 1: (main:TEST_ERROR:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits (clean_replay=PASS)) |
| body deadline 2 s too long (s665a) | PROBLEM, runner rc 1: (main:TEST_ERROR:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits (clean_replay=PASS)) | PROBLEM, runner rc 1: (main:TEST_ERROR:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits (clean_replay=PASS)) |
| drains the body 2 s after the deadline (s665a) | PROBLEM, runner rc 1: (main:TIMEOUT:child timed out) | PROBLEM, runner rc 1: (main:TIMEOUT:child timed out) |
| body stop 2 s late by busy loop (s645a/s655a/s665a) | PROBLEM, runner rc 1: (main:TEST_ERROR:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits (clean_replay=PASS)) | PROBLEM, runner rc 1: (main:TEST_ERROR:TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits (clean_replay=PASS)) |
| body stop late by 'with lock:' alone, timer started early (s665a purelock) | PROBLEM, runner rc 1: (main:TIMEOUT:child timed out) | PROBLEM, runner rc 1: (main:TIMEOUT:child timed out) |
| A failed lookup handed over 2 s late by its own thread (found by my sweep) | PROBLEM: main, `TEST_ERROR`, `test_r3_g1_bounded_name_lookup` | killed now by `s553a:TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline` (row 73) |

## 4. Not killed: extra waits that the check on waits cannot see

The first six were built by s673a, the two `os.system` cases before the handshake and after the lookup by s684a, the other four by s695a. All were run through this runner on the final files (`logs/cases.txt`).

| Fault | Round 2's runner | Now |
|---|---|---|
| handshake stop 2 s late by 'with lock:' on a lock taken without acquire() | killed by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | **not killed** |
| body stop 2 s late by 'with lock:' on a lock taken without acquire() | killed by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | **not killed** |
| handshake stop 2 s late by a loop that reads no clock | killed by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | **not killed** |
| body stop 2 s late by a loop that reads no clock | killed by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | **not killed** |
| handshake stop 2 s late by a C function not on the list, os.system('sleep 2') | killed by `s553a:TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline` | **not killed** |
| body stop 2 s late by a C function not on the list, os.system('sleep 2') | killed by `s553a:TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline` | **not killed** |
| 2 s wait between the TCP connect and the handshake, by 'with lock:' on a lock taken without acquire() | killed by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | **not killed** |
| cut-off lookup handed back 2 s late, by 'with lock:' on a lock taken without acquire() | killed by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | **not killed** |
| 2 s wait between the TCP connect and the handshake, by a loop that reads no clock | killed by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | **not killed** |
| cut-off lookup handed back 2 s late, by a loop that reads no clock | killed by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | **not killed** |
| 2 s wait between the TCP connect and the handshake, by a C function not on the list, os.system('sleep 2') | killed by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | **not killed** |
| cut-off lookup handed back 2 s late, by a C function not on the list, os.system('sleep 2') | killed by `main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup` | **not killed** |

**Why these stay as limits.** The reason is the kind of wait, not the place, so expect the same anywhere in the call.

| Cases | Reason |
|---|---|
| The 4 `with lock:` cases | Python reports no call when a `with` statement takes a lock, so the check sees nothing |
| The 4 loop cases | A loop that reads no clock makes no call. Counting executed lines might catch it; that was not tried |
| The 4 `os.system` cases | A C function is seen only if its name is on the check's list. A name can be added, but the list is never complete |

We know of no simple check for the first two without a clock limit. Those were removed because a slow machine turned them into false kills (Beta's R2 Q5). The request states all three kinds.

## 5. The search for others

A 2 s sleep before each of the 245 statements in lines 408 to 815 of the module, one at a time (s673a; first pass: `restore2/logs/sweep_stage1.txt`, `sweep_stage2.txt`; after the second restoration: `sweep1_final.txt`, `sweep2_final.txt`).
One more place was red in round 2 and green in the package: the failed lookup, now row 73. This covers sleeps in the sender part only; the time-limit faults are not sleeps, and it did not find them. It is not a proof that no other fault exists.
