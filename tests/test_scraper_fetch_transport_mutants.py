#!/usr/bin/env python3
"""In-memory mutation suite for utils/scraper_fetch_transport.py and tripwire guard."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest


_REPO_ROOT = Path(__file__).resolve().parents[1]
_THIS_PATH = Path(__file__).resolve()
_TRANSPORT_PATH = _REPO_ROOT / "utils" / "scraper_fetch_transport.py"
_TEST_PATH = _REPO_ROOT / "tests" / "test_scraper_fetch_transport.py"
_S536A_PATH = _REPO_ROOT / "tests" / "test_scraper_fetch_transport_attack_s536a.py"
_S545A_PATH = _REPO_ROOT / "tests" / "test_scraper_fetch_transport_attack_s545a.py"
_S553A_PATH = _REPO_ROOT / "tests" / "test_scraper_fetch_transport_attack_s553a.py"

_SUITE_ORDER: tuple[str, ...] = ("main", "s536a", "s545a", "s553a")
_SUITE_PATHS: dict[str, Path] = {
    "main": _TEST_PATH,
    "s536a": _S536A_PATH,
    "s545a": _S545A_PATH,
    "s553a": _S553A_PATH,
}
_EXPECTED_EXECUTED: dict[str, int] = {
    "main": 65,
    "s536a": 26,
    "s545a": 41,
    "s553a": 46,
}
# Which tests must run, by name, in each suite (Beta R2 Q5; ruling 2026-12-23 10:56 AM). The
# names of the tests that ran must equal this list: one missing, extra or renamed is
# NAME_MISMATCH, never PASS. Adding or renaming a test means editing this list on purpose.
# s553a's test_GAP3_ is left out here because the runner leaves it out.
_EXPECTED_TEST_NAMES: dict[str, tuple[str, ...]] = {
    "main": (
        "TestNetworkTripwire.test_01_tripwire_trips_on_all_socket_primitives",
        "TestNetworkTripwire.test_02_https_sender_hits_tripwire_without_mock",
        "TestRound1FixesAndRules.test_c01_robots_redirect_to_listed_page_and_cross_host_loop",
        "TestRound1FixesAndRules.test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers",
        "TestRound1FixesAndRules.test_c03_unexpected_send_errors_malformed_response_and_base_exceptions",
        "TestRound1FixesAndRules.test_c04_robots_utf8_bom_stripped_and_invalid_utf8_refused",
        "TestRound1FixesAndRules.test_c05_https_sender_maps_unexpected_exceptions_and_always_closes",
        "TestRound1FixesAndRules.test_c06_fetch_run_constructor_validates_directly",
        "TestRound1FixesAndRules.test_c07_hosts_dot_and_inet_aton_checked_without_socket",
        "TestRound1FixesAndRules.test_c08_wait_loop_rechecks_clock_and_stops_on_clock_stuck",
        "TestRound1FixesAndRules.test_c09_body_size_and_request_deadline_limits",
        "TestRound1FixesAndRules.test_c10_relative_single_slash_redirects",
        "TestRound1FixesAndRules.test_c11_crawl_delay_honoured_up_to_limit_and_over_limit_closes_host",
        "TestRound1FixesAndRules.test_c12_body_cuts_short_body_and_tls_boundaries",
        "TestRound1FixesAndRules.test_c13_and_attack_survivor_killers",
        "TestRound2FixesAndRules.test_r2_c01_every_socket_read_timed_and_timeout_capped",
        "TestRound2FixesAndRules.test_r2_c02_wire_bytes_counted_with_overhead_allowance",
        "TestRound2FixesAndRules.test_r2_c03_fetchrun_deadline_checked_for_any_sender",
        "TestRound2FixesAndRules.test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups",
        "TestRound2FixesAndRules.test_r2_c05_tls_cut_vs_proper_close_on_lengthless_body",
        "TestRound2FixesAndRules.test_r2_c06_run_broken_on_clock_sleep_or_record_fault",
        "TestRound2FixesAndRules.test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path",
        "TestRound2FixesAndRules.test_r2_c08_docstring_and_attack_mutant_killers",
        "TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup",
        "TestRound3FixesAndRules.test_r3_g2_malformed_listed_path_refused",
        "TestRound3FixesAndRules.test_r3_g4_42_pre_read_deadline_boundary",
        "TestRound3FixesAndRules.test_r3_g4_m38_robots_group_boundary",
        "TestRound4R1EncodedSeparators.test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines",
        "TestRound4R2RobotsTracebackLeak.test_r4_r2_malformed_robots_rule_has_no_context_or_marker_and_closes_host",
        "TestRound4R2RobotsTracebackLeak.test_r4_r2_timed_counting_reader_timeout_raises_outside_except",
        "TestRound5Step1PathRuleAndProperty.test_r5_r51_fixed_refused_and_accepted_cases_with_real_reader_and_wire",
        "TestRound5Step1PathRuleAndProperty.test_r5_r52_property_5000_random_paths_against_real_reader_and_wire",
        "TestRound5Step1PathRuleAndProperty.test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror",
        "TestRule10Success200Only.test_only_status_200_succeeds_others_return_bad_status",
        "TestRule11To13PageRecordAndLeakGuards.test_failed_request_records_zero_bytes_and_system_clock",
        "TestRule11To13PageRecordAndLeakGuards.test_fetched_page_fields_sha256_dispatch_time_and_records",
        "TestRule11To13PageRecordAndLeakGuards.test_marker_never_leaks_and_exception_chain_is_clean",
        "TestRule14HttpsSender.test_https_sender_error_mappings_and_close_on_error",
        "TestRule14HttpsSender.test_https_sender_has_no_tls_disable_switch",
        "TestRule14HttpsSender.test_https_sender_method_headers_timeout_tls_and_close_on_success",
        "TestRule1And2SettingsAndOpenFetchRun.test_missing_cap_or_timeout_fails_with_code_and_calls_nothing",
        "TestRule1And2SettingsAndOpenFetchRun.test_refuses_bool_nan_inf_wrong_types_and_bounds",
        "TestRule1And2SettingsAndOpenFetchRun.test_refuses_invalid_hosts_paths_and_user_agents",
        "TestRule1And2SettingsAndOpenFetchRun.test_settings_and_allowed_page_have_no_defaults_and_are_frozen",
        "TestRule1And2SettingsAndOpenFetchRun.test_valid_boundary_settings_accepted",
        "TestRule3And4OrderLockAndGap.test_gap_measured_from_end_of_request_to_start_of_next_per_host",
        "TestRule3And4OrderLockAndGap.test_not_listed_refused_before_closed_host_or_any_request",
        "TestRule3And4OrderLockAndGap.test_single_run_lock_serializes_concurrent_fetch_calls",
        "TestRule5Caps.test_host_cap_exact_boundary_blocks_host_while_other_host_works",
        "TestRule5Caps.test_retries_and_redirects_count_even_when_cap_checked_later",
        "TestRule5Caps.test_run_cap_exact_boundary_counts_robots_retries_and_redirects",
        "TestRule6RetriesAndBackoff.test_backoff_ceiling_reached",
        "TestRule6RetriesAndBackoff.test_no_retry_on_404_400_401_403_204_or_tls_error",
        "TestRule6RetriesAndBackoff.test_owner_backoff_5_then_10_on_retryable_failures",
        "TestRule6RetriesAndBackoff.test_retry_budget_shared_across_redirect_hops_and_separate_for_robots",
        "TestRule7RetryAfter.test_longest_of_backoff_gap_retry_after_and_malformed_ignored",
        "TestRule7RetryAfter.test_retry_after_120_allowed_and_121_closes_host_even_with_no_retry_left",
        "TestRule7RetryAfter.test_retry_after_http_date_limits_and_next_page_carryover",
        "TestRule8Robots.test_robots_disallowed_closes_host_for_run_while_other_host_works",
        "TestRule8Robots.test_robots_read_once_404_and_410_allow_and_never_calls_read",
        "TestRule8Robots.test_unreadable_robots_cases_close_host",
        "TestRule9And10RedirectsAndStatus.test_cross_host_redirect_disallowed_by_target_robots_closes_only_target",
        "TestRule9And10RedirectsAndStatus.test_redirect_refusals_not_listed_loop_and_bad_redirect",
        "TestRule9And10RedirectsAndStatus.test_redirects_301_302_303_307_308_and_port_443_and_cross_host_robots",
        "TestRule9And10RedirectsAndStatus.test_robots_redirect_to_listed_host_robots",
    ),
    "s536a": (
        "TestHttpsSenderHeld.test_no_proxy_from_environment",
        "TestHttpsSenderHeld.test_parse_failures_map_to_connection_error_without_text",
        "TestHttpsSenderHeld.test_read_time_errors",
        "TestHttpsSenderHeld.test_redirect_is_returned_not_followed",
        "TestLockHeld.test_sleep_that_raises_sends_nothing_more_and_frees_lock",
        "TestLockHeld.test_threads_serialise_and_lock_freed_after_failure",
        "TestOpenFaults.test_F1_robots_redirect_to_listed_page_reads_robots_once",
        "TestOpenFaults.test_F2_retry_after_309_digits_closes_host",
        "TestOpenFaults.test_F2b_retry_after_4301_digits_closes_host",
        "TestOpenFaults.test_F3_sender_exception_text_does_not_escape",
        "TestOpenFaults.test_F3b_failed_send_still_keeps_the_gap_and_is_recorded",
        "TestOpenFaults.test_F3c_plain_send_error_maps_to_a_code",
        "TestOpenFaults.test_F4_robots_with_bom_is_honoured",
        "TestOpenFaults.test_F5_https_sender_maps_any_read_error_without_text",
        "TestOpenFaults.test_G1_fetchrun_constructor_validates",
        "TestOpenFaults.test_G2_hex_ip_host_refused",
        "TestOpenFaults.test_G3_gap_kept_when_sleep_returns_early",
        "TestOpenFaults.test_N1_send_response_repr_has_no_header_text",
        "TestRedirectFormsHeld.test_accepted_forms_go_only_to_the_listed_page",
        "TestRedirectFormsHeld.test_no_request_after_refused_location",
        "TestRedirectFormsHeld.test_two_location_headers_any_case",
        "TestRetryAfterValuesHeld.test_values",
        "TestSurvivorKillersHeld.test_dispatch_time_is_the_start_of_the_request",
        "TestSurvivorKillersHeld.test_redirect_into_a_closed_host_sends_nothing_there",
        "TestSurvivorKillersHeld.test_robots_chain_back_to_a_host_in_progress_is_a_loop",
        "TestSurvivorKillersHeld.test_robots_group_for_our_agent_beats_star",
    ),
    "s545a": (
        "TestOpenFaults.test_A1_trailer_flood_is_neither_sized_nor_timed",
        "TestOpenFaults.test_A2_end_of_body_after_the_deadline_is_success",
        "TestOpenFaults.test_A3_fetchrun_does_not_check_the_deadline",
        "TestOpenFaults.test_A4_reads_continue_after_the_deadline_in_1xx_and_chunk_lines",
        "TestOpenFaults.test_D1_decimal_crawl_delay_over_limit_is_ignored",
        "TestOpenFaults.test_D2_decimal_crawl_delay_under_limit_is_ignored",
        "TestOpenFaults.test_F1_clock_fault_after_send_loses_the_gap",
        "TestOpenFaults.test_F2_partial_page_bytes_live_in_the_raised_exception",
        "TestReadyAndBriefHeld.test_docstring_names_the_robots_limit",
        "TestRuleASettingsHeld.test_bad_values_refused",
        "TestRuleASettingsHeld.test_fetchrun_constructor_refuses_the_same",
        "TestRuleASettingsHeld.test_missing_field_has_no_default",
        "TestRuleASettingsHeld.test_none_is_cap_or_timeout_not_set",
        "TestRuleASettingsHeld.test_send_receives_both_limits",
        "TestRuleASizeHeld.test_fetchrun_body_over_limit_not_retried_and_counted_once",
        "TestRuleASizeHeld.test_https_sender_boundary_content_length_and_lengthless",
        "TestRuleASizeHeld.test_robots_over_limit_is_unreadable",
        "TestRuleBRedirectsHeld.test_empty_and_two_locations",
        "TestRuleBRedirectsHeld.test_followed",
        "TestRuleBRedirectsHeld.test_loop_that_does_not_pass_the_first_page",
        "TestRuleBRedirectsHeld.test_refused_without_a_further_request",
        "TestRuleBRedirectsHeld.test_relative_hop_obeys_robots_caps_and_size",
        "TestRuleBRedirectsHeld.test_relative_loop_and_leave_and_return",
        "TestRuleBRedirectsHeld.test_robots_relative_redirect_to_listed_page_reads_robots_once",
        "TestRuleDCrawlDelayHeld.test_integer_values",
        "TestRuleDCrawlDelayHeld.test_limit_setting_is_the_bound",
        "TestRuleDCrawlDelayHeld.test_other_agent_group_does_not_apply",
        "TestRuleDCrawlDelayHeld.test_over_limit_closes_after_one_request",
        "TestRuleERetryAfterHeld.test_a_later_longer_value_raises_the_wait",
        "TestRuleERetryAfterHeld.test_any_value_over_limit_closes",
        "TestRuleERetryAfterHeld.test_longer_wins_any_order_and_form",
        "TestRuleFCutHeld.test_cut_is_retried_with_backoff_and_counted_once_per_try",
        "TestRuleFCutHeld.test_cut_then_success_returns_only_the_full_page",
        "TestRuleFCutHeld.test_https_sender_cuts_carry_no_page_bytes",
        "TestRuleFCutHeld.test_odd_byte_counts_from_a_sender_record_zero",
        "TestRuleGHostsHeld.test_listed_forms",
        "TestRuleGHostsHeld.test_no_accepted_host_parses_as_an_address",
        "TestStateHeld.test_keyboard_interrupt_in_send_stores_end_and_record",
        "TestStateHeld.test_record_raising_keeps_end_time_and_frees_lock",
        "TestStateHeld.test_two_threads_never_overlap",
        "TestTlsCutOnLengthlessBody.test_F3_tls_cut_on_lengthless_body_returns_the_partial_page",
    ),
    "s553a": (
        "TestFindings.test_GAP2_listed_path_with_bracket_authority_refused_invalid_path",
        "TestFindings.test_NIT1_pin_returns_200_with_chunk_framing_in_page",
        "TestFindings.test_NIT1_transfer_encoding_other_than_bare_chunked_returns_the_framing_as_the_page",
        "TestFindings.test_NIT2_pin_returns_first_content_length_bytes",
        "TestFindings.test_NIT2_two_different_content_lengths_return_a_page",
        "TestFindings.test_NIT3_content_encoding_is_not_checked",
        "TestFindings.test_NIT3_pin_returns_gzip_prefix_bytes_as_supplied",
        "TestFindings.test_NIT4_other_base_exception_from_send_escapes_uncoded",
        "TestFindings.test_NIT4_pin_other_base_exception_escapes_as_custom_exception",
        "TestFindingsTls.test_NIT5_cut_before_the_headers_end_is_a_tls_error_and_never_retried",
        "TestFindingsTls.test_NIT5_pin_partial_status_line_cut_gives_send_tls_error_and_one_attempt",
        "TestNewSurfaceClockBackwards.test_clock_that_stops_during_a_wait_sends_nothing",
        "TestNewSurfaceClockBackwards.test_gap_holds_when_the_clock_goes_back_between_fetches",
        "TestNewSurfaceFraming.test_compressed_bodies_are_never_inflated",
        "TestNewSurfaceFraming.test_content_length_cases",
        "TestNewSurfaceFraming.test_header_floods",
        "TestNewSurfaceFraming.test_hostile_chunk_sizes",
        "TestNewSurfaceRedirects.test_chain_back_to_the_start_is_a_loop",
        "TestNewSurfaceRedirects.test_followed",
        "TestNewSurfaceRedirects.test_refused",
        "TestNewSurfaceRobots.test_cases",
        "TestPoint1HardStop.test_100_continue_flood_and_chunk_size_lines_are_timed",
        "TestPoint1HardStop.test_G4_42_pre_read_deadline_boundary_attempts_no_read",
        "TestPoint1HardStop.test_chunked_trailers_are_timed_and_counted",
        "TestPoint1HardStop.test_fetchrun_checks_the_deadline_for_any_sender",
        "TestPoint1HardStop.test_never_ending_headers_stop_at_the_deadline",
        "TestPoint1HardStop.test_slow_drip_body_under_per_read_timeout_stops_at_the_deadline",
        "TestPoint1HardStop.test_wire_bytes_over_the_allowance_fail_even_with_a_small_body",
        "TestPoint1LookupBound.test_GAP1_lookup_phase_is_bounded_by_the_deadline",
        "TestPoint1TlsLocal.test_GAP1_tls_handshake_is_not_bounded_by_the_deadline",
        "TestPoint1TlsLocal.test_slow_drip_body_over_tls_stops_at_the_deadline",
        "TestPoint2And3CrawlDelay.test_G4_M38_robots_group_boundary_uses_robotparser_chosen_delay",
        "TestPoint2And3CrawlDelay.test_decimals_are_honoured",
        "TestPoint2And3CrawlDelay.test_group_choice_matches_pythons_reader_on_random_files",
        "TestPoint2And3CrawlDelay.test_hostile_forms_close_the_host",
        "TestPoint2And3CrawlDelay.test_only_the_chosen_group_counts",
        "TestPoint2And3CrawlDelay.test_over_sixty_closes_after_the_robots_read_only",
        "TestPoint2And3CrawlDelay.test_two_values_in_one_group_take_the_longer",
        "TestPoint4And5InFetchRun.test_cut_is_retried_with_waits_and_each_count_is_recorded",
        "TestPoint4And5TlsCut.test_clean_tls_close_on_lengthless_page_is_a_page",
        "TestPoint4And5TlsCut.test_cut_on_lengthless_page_fails_and_keeps_only_the_count",
        "TestPoint4And5TlsCut.test_cut_short_of_content_length_fails",
        "TestPoint4And5TlsCut.test_limit_is_stated_in_the_docstring",
        "TestPoint6FailClosed.test_every_fault_position_breaks_the_run_with_one_fixed_code",
        "TestPoint7OwnersYesNoSwitch.test_docstring_states_the_owners_yes_and_the_dry_run",
        "TestPoint7OwnersYesNoSwitch.test_there_is_no_switch_in_the_code",
    ),
}
_EXPECTED_XFAIL_IDS: dict[str, frozenset[str]] = {
    "main": frozenset(),
    "s536a": frozenset(),
    "s545a": frozenset(),
    "s553a": frozenset({
        "TestFindings.test_NIT1_transfer_encoding_other_than_bare_chunked_returns_the_framing_as_the_page",
        "TestFindings.test_NIT2_two_different_content_lengths_return_a_page",
        "TestFindings.test_NIT3_content_encoding_is_not_checked",
        "TestFindings.test_NIT4_other_base_exception_from_send_escapes_uncoded",
        "TestFindingsTls.test_NIT5_cut_before_the_headers_end_is_a_tls_error_and_never_retried",
    }),
}
_STATUS_EXIT_CODES: dict[str, int] = {
    "PASS": 0,
    "FAIL": 1,
    "BAD_PATTERN": 2,
    "SYNTAX_ERROR": 3,
    "TRIPWIRE_LEAK": 4,
    "UNAVAILABLE": 5,
    "TEST_ERROR": 6,
    "UNEXPECTED_SUCCESS": 7,
    "COUNT_MISMATCH": 8,
    "XFAIL_MISMATCH": 9,
    "NAME_MISMATCH": 10,
}

# Rows declared known equivalent (owner ruling 2026-12-22 9:42 PM). Key: 1-based row id.
# Value: (exact row name, one-line reason). A declared row is still applied and run.
# SURVIVED is then expected and is not red. KILLED is a problem: the declaration is
# false and must be removed. NOT-APPLIED (BAD_PATTERN), SYNTAX_ERROR, a timeout or any
# other child status stays a problem. Only row 55 may be listed here.
_DECLARED_EQUIVALENTS: dict[int, tuple[str, str]] = {
    55: (
        "r3 G2: malformed listed path '//' accepted",
        "on Python 3.10.12, _robotparser_step1 refuses every '//', scheme and host path by itself; no answer differs on 2.6M paths"
        " (docs/drafts/fetch_transport_attack6_20261222/ATTACK_s587a.md, B4)",
    ),
}


MUTANTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "ignore Retry-After",
        "transport",
        (
            "        too_long, delay = _parse_retry_after(\n"
            "            headers,\n"
            "            utc_end,\n"
            "            float(self._settings.retry_after_limit_seconds),\n"
            "        )\n"
        ),
        "        too_long, delay = (False, None)\n",
    ),
    (
        "exceed the run cap",
        "transport",
        "        if self._run_requests_sent >= self._settings.run_request_cap:\n",
        "        if self._run_requests_sent > self._settings.run_request_cap:\n",
    ),
    (
        "exceed the host cap",
        "transport",
        "        if self._host_requests_sent.get(host, 0) >= self._settings.host_request_cap:\n",
        "        if self._host_requests_sent.get(host, 0) > self._settings.host_request_cap:\n",
    ),
    (
        "fetch a page that is not listed",
        "transport",
        (
            "            if type(page) is not AllowedPage or page not in self._allowed_pages:\n"
            "                raise FetchError(NOT_LISTED)\n"
        ),
        "            if False:\n                raise FetchError(NOT_LISTED)\n",
    ),
    (
        "drop the timeout argument",
        "transport",
        "                timeout=timeout_seconds,\n",
        "",
    ),
    (
        "retry a 404",
        "transport",
        "    return status == 429 or 500 <= status <= 599\n",
        "    return status in (404, 429) or 500 <= status <= 599\n",
    ),
    (
        "skip robots.txt",
        "transport",
        (
            "    def _ensure_allowed_by_robots(self, host: str, path: str) -> None:\n"
            "        if host in self._robots_in_progress:\n"
            "            raise FetchError(REDIRECT_LOOP)\n"
            "        if host not in self._robots_parsers:\n"
        ),
        (
            "    def _ensure_allowed_by_robots(self, host: str, path: str) -> None:\n"
            "        return\n"
            "        if host not in self._robots_parsers:\n"
        ),
    ),
    (
        "certificate check off",
        "transport",
        "            context = ssl.create_default_context()\n",
        "            context = ssl._create_unverified_context()\n",
    ),
    (
        "send POST",
        "transport",
        '                conn.request("GET", path, headers=headers)\n',
        '                conn.request("POST", path, headers=headers)\n',
    ),
    (
        "leave retries out of the cap",
        "transport",
        (
            "            self._check_caps(current.host)\n"
            "            self._wait_before_send(current.host, backoff_target_mono)\n"
            "            backoff_target_mono = None\n"
            "            self._charge_cap(current.host)\n"
        ),
        (
            "            if attempt == 1:\n"
            "                self._check_caps(current.host)\n"
            "            self._wait_before_send(current.host, backoff_target_mono)\n"
            "            backoff_target_mono = None\n"
            "            if attempt == 1:\n"
            "                self._charge_cap(current.host)\n"
        ),
    ),
    (
        "leave redirects out of the cap",
        "transport",
        (
            "            self._check_caps(current.host)\n"
            "            self._wait_before_send(current.host, backoff_target_mono)\n"
            "            backoff_target_mono = None\n"
            "            self._charge_cap(current.host)\n"
        ),
        (
            "            if len(seen) == 1:\n"
            "                self._check_caps(current.host)\n"
            "            self._wait_before_send(current.host, backoff_target_mono)\n"
            "            backoff_target_mono = None\n"
            "            if len(seen) == 1:\n"
            "                self._charge_cap(current.host)\n"
        ),
    ),
    (
        "fetch with no cap set",
        "transport",
        (
            "def _validate_cap(value: object) -> None:\n"
            "    if value is None:\n"
            "        raise FetchConfigError(CAP_OR_TIMEOUT_NOT_SET)\n"
        ),
        (
            "def _validate_cap(value: object) -> None:\n"
            "    if value is None:\n"
            "        return\n"
        ),
    ),
    (
        "fetch with no timeout set",
        "transport",
        (
            "def _validate_timeout(value: object) -> None:\n"
            "    if value is None:\n"
            "        raise FetchConfigError(CAP_OR_TIMEOUT_NOT_SET)\n"
        ),
        (
            "def _validate_timeout(value: object) -> None:\n"
            "    if value is None:\n"
            "        return\n"
        ),
    ),
    (
        "drop the gap",
        "transport",
        "                gap_target = last_end + float(host_gap)\n",
        "                gap_target = last_end\n",
    ),
    (
        "follow a redirect without the list check",
        "transport",
        (
            "        if target not in self._allowed_pages and not is_allowed_robots:\n"
            "            raise FetchError(REDIRECT_NOT_LISTED)\n"
        ),
        (
            "        if False:\n"
            "            raise FetchError(REDIRECT_NOT_LISTED)\n"
        ),
    ),
    (
        'read an unreadable robots file as "no robots file"',
        "transport",
        (
            "        if caught_code is not None:\n"
            "            if caught_code in (\n"
            "                RUN_CAP_REACHED,\n"
            "                HOST_CAP_REACHED,\n"
            "                CLOCK_STUCK,\n"
            "                RUN_BROKEN,\n"
            "            ):\n"
            "                raise FetchError(caught_code)\n"
            "            closed_code = self._closed_hosts.get(host)\n"
            "            if closed_code is not None:\n"
            "                raise FetchError(closed_code)\n"
            "            self._close_host(host, ROBOTS_UNREADABLE)\n"
            "            raise FetchError(ROBOTS_UNREADABLE)\n"
        ),
        (
            "        if caught_code is not None:\n"
            "            self._robots_parsers[host] = None\n"
            "            return\n"
        ),
    ),
    (
        "put the sender's exception text in FetchError",
        "transport",
        (
            "            except (SendConnectionError, OSError, http.client.HTTPException) as exc:\n"
            "                error_code = CONNECTION_ERROR\n"
        ),
        (
            "            except (SendConnectionError, OSError, http.client.HTTPException) as exc:\n"
            '                raise FetchError(f"{CONNECTION_ERROR}: {exc}")\n'
        ),
    ),
    (
        "no backoff ceiling",
        "transport",
        "        return min(raw, float(self._settings.backoff_ceiling_seconds))\n",
        "        return raw\n",
    ),
    (
        "ask a closed host again",
        "transport",
        (
            "            closed_code = self._closed_hosts.get(page.host)\n"
            "            if closed_code is not None:\n"
            "                raise FetchError(closed_code)\n"
        ),
        (
            "            closed_code = self._closed_hosts.get(page.host)\n"
            "            if False:\n"
            "                raise FetchError(closed_code)\n"
        ),
    ),
    (
        "let a connection through the tripwire",
        "test",
        (
            "def _tripwire_create_connection(*args, **kwargs):\n"
            '    raise NetworkTripwireError("G-NO-NETWORK-TRIPS: socket.create_connection blocked")\n'
        ),
        (
            "def _tripwire_create_connection(*args, **kwargs):\n"
            "    return None\n"
        ),
    ),
    (
        "redirect into a closed host",
        "transport",
        (
            "                closed_code = self._closed_hosts.get(target.host)\n"
            "                if closed_code is not None:\n"
            "                    raise FetchError(closed_code)\n"
        ),
        (
            "                closed_code = self._closed_hosts.get(target.host)\n"
            "                if False:\n"
            "                    raise FetchError(closed_code)\n"
        ),
    ),
    (
        "dispatch time set to end time",
        "transport",
        (
            "        return _SendOutcome(\n"
            "            response=response,\n"
            "            error_code=error_code,\n"
            "            dispatched_at=dispatch_utc,\n"
            "            mono_end=mono_end,\n"
            "            utc_end=utc_end,\n"
            "        )\n"
        ),
        (
            "        return _SendOutcome(\n"
            "            response=response,\n"
            "            error_code=error_code,\n"
            "            dispatched_at=utc_end,\n"
            "            mono_end=mono_end,\n"
            "            utc_end=utc_end,\n"
            "        )\n"
        ),
    ),
    (
        "robots checked for '*'",
        "transport",
        "        if parser is not None and not parser.can_fetch(self._settings.user_agent, path):\n",
        '        if parser is not None and not parser.can_fetch("*", path):\n',
    ),
    (
        "robots loop not detected",
        "transport",
        (
            '                if kind == KIND_ROBOTS and target.path == "/robots.txt":\n'
            "                    if target.host in self._robots_in_progress:\n"
            "                        raise FetchError(REDIRECT_LOOP)\n"
        ),
        (
            '                if kind == KIND_ROBOTS and target.path == "/robots.txt":\n'
            "                    if False:\n"
            "                        raise FetchError(REDIRECT_LOOP)\n"
        ),
    ),
    (
        "change 1: robots redirect to listed page re-reads robots",
        "transport",
        (
            "    def _ensure_allowed_by_robots(self, host: str, path: str) -> None:\n"
            "        if host in self._robots_in_progress:\n"
            "            raise FetchError(REDIRECT_LOOP)\n"
        ),
        (
            "    def _ensure_allowed_by_robots(self, host: str, path: str) -> None:\n"
            "        if False:\n"
            "            raise FetchError(REDIRECT_LOOP)\n"
        ),
    ),
    (
        "change 2: Retry-After takes first valid header instead of longest",
        "transport",
        "        if delay is not None and (best_delay is None or delay > best_delay):\n",
        "        if delay is not None and best_delay is None:\n",
    ),
    (
        "change 3: unexpected send error mapped to CONNECTION_ERROR",
        "transport",
        (
            "            except Exception:\n"
            "                error_code = SEND_FAILED\n"
        ),
        (
            "            except Exception:\n"
            "                error_code = CONNECTION_ERROR\n"
        ),
    ),
    (
        "change 4: robots decoded without BOM strip",
        "transport",
        '            text = robots_result.body.decode("utf-8-sig")\n',
        '            text = robots_result.body.decode("utf-8")\n',
    ),
    (
        "change 5: HttpsSender leaks unexpected read error text",
        "transport",
        (
            "        except Exception:\n"
            "            chunks.clear()\n"
            "            error_cls = SendConnectionError\n"
        ),
        (
            "        except Exception as exc:\n"
            "            chunks.clear()\n"
            "            raise SendConnectionError(str(exc))\n"
        ),
    ),
    (
        "change 6: FetchRun constructor skips settings validation",
        "transport",
        (
            "        _validate_settings(settings)\n"
            "        _validate_dependencies(send=send, clock=clock, sleep=sleep, record=record)\n"
        ),
        "        _validate_dependencies(send=send, clock=clock, sleep=sleep, record=record)\n",
    ),
    (
        "change 7: host without a dot accepted",
        "transport",
        (
            "    if len(labels) < 2:\n"
            "        return False\n"
        ),
        (
            "    if False:\n"
            "        return False\n"
        ),
    ),
    (
        "change 8: stuck monotonic clock ignored in wait loop",
        "transport",
        (
            "                if next_mono <= now_mono:\n"
            "                    raise FetchError(CLOCK_STUCK)\n"
        ),
        (
            "                if next_mono <= now_mono:\n"
            "                    break\n"
        ),
    ),
    (
        "change 9: HttpsSender omits body size cap check",
        "transport",
        (
            "                        if total_bytes > max_body_bytes:\n"
            "                            chunks.clear()\n"
            "                            error_cls = SendBodyTooLarge\n"
            "                            break\n"
        ),
        (
            "                        if False:\n"
            "                            chunks.clear()\n"
            "                            error_cls = SendBodyTooLarge\n"
            "                            break\n"
        ),
    ),
    (
        "change 10: single-slash relative redirect refused",
        "transport",
        (
            '        if raw_loc.startswith("/"):\n'
            '            if raw_loc.startswith("//") or "\\\\" in raw_loc:\n'
            "                raise FetchError(REDIRECT_NOT_LISTED)\n"
            "            target = AllowedPage(host=current_host, path=raw_loc)\n"
        ),
        (
            "        if False:\n"
            "            target = AllowedPage(host=current_host, path=raw_loc)\n"
        ),
    ),
    (
        "change 11: Crawl-delay over limit accepted",
        "transport",
        (
            "            if _cmp_decimal_tuples(best_tuple, limit_tuple) > 0:\n"
            "                self._close_host(host, CRAWL_DELAY_TOO_LONG)\n"
            "                raise FetchError(CRAWL_DELAY_TOO_LONG)\n"
        ),
        (
            "            if False:\n"
            "                self._close_host(host, CRAWL_DELAY_TOO_LONG)\n"
            "                raise FetchError(CRAWL_DELAY_TOO_LONG)\n"
        ),
    ),
    (
        "change 12: short body with Content-Length accepted as complete",
        "transport",
        (
            "                            if remaining is not None and remaining != 0:\n"
            "                                chunks.clear()\n"
            "                                error_cls = SendConnectionError\n"
        ),
        (
            "                            if False:\n"
            "                                chunks.clear()\n"
            "                                error_cls = SendConnectionError\n"
        ),
    ),
    (
        "s545a C9: FetchRun skips body size re-check",
        "transport",
        "                elif len(validated.body) > int(self._settings.max_body_bytes):\n",
        "                elif False:\n",
    ),
    (
        "s545a X03: negative bytes_received accepted",
        "transport",
        "    if _is_plain_int(val) and val >= 0:\n",
        "    if _is_plain_int(val):\n",
    ),
    (
        "s545a X15: redirect hops not added to seen",
        "transport",
        "                seen.add(target)\n",
        "                pass\n",
    ),
    (
        "s545a X19: later longer Retry-After not kept",
        "transport",
        "            if prev is None or until_mono > prev:\n",
        "            if prev is None:\n",
    ),
    (
        "s545a X24: robotparser ValueError escapes",
        "transport",
        (
            "        parse_ok = True\n"
            "        try:\n"
            "            parser.parse(sanitized_lines)\n"
            "        except ValueError:\n"
            "            parse_ok = False\n"
            "        if not parse_ok:\n"
            "            self._close_host(host, ROBOTS_UNREADABLE)\n"
            "            raise FetchError(ROBOTS_UNREADABLE)\n"
        ),
        "        parser.parse(sanitized_lines)\n",
    ),
    (
        "r2 change 1: socket reader omits deadline check",
        "transport",
        (
            "        if time_left <= 0:\n"
            "            raise SendDeadlineExceeded()\n"
        ),
        (
            "        if False:\n"
            "            raise SendDeadlineExceeded()\n"
        ),
    ),
    (
        "r2 change 1b: socket timeout not capped to remaining deadline",
        "transport",
        "            settimeout(min(self.timeout_seconds, time_left))\n",
        "            settimeout(self.timeout_seconds)\n",
    ),
    (
        "r2 change 2: socket reader omits wire byte limit",
        "transport",
        (
            "        if self.wire_bytes > self.wire_limit_bytes:\n"
            "            raise SendBodyTooLarge()\n"
        ),
        (
            "        if False:\n"
            "            raise SendBodyTooLarge()\n"
        ),
    ),
    (
        "r2 change 3: FetchRun omits post-send deadline check",
        "transport",
        "                and mono_end - mono_start > float(self._settings.request_deadline_seconds)\n",
        "                and False\n",
    ),
    (
        "r2 change 4a: Crawl-delay takes last value instead of longest",
        "transport",
        "            if best_tuple is None or _cmp_decimal_tuples(parsed, best_tuple) > 0:\n",
        "            if True:\n",
    ),
    (
        "r2 change 4b: malformed Crawl-delay ignored instead of ROBOTS_UNREADABLE",
        "transport",
        (
            "            if parsed is None:\n"
            "                self._close_host(host, ROBOTS_UNREADABLE)\n"
            "                raise FetchError(ROBOTS_UNREADABLE)\n"
        ),
        (
            "            if parsed is None:\n"
            "                continue\n"
        ),
    ),
    (
        "r2 change 4c: decimal Crawl-delay rejected",
        "transport",
        "    if not _PLAIN_DECIMAL_RE.fullmatch(raw):\n",
        "    if not _WHOLE_SECONDS_RE.fullmatch(raw):\n",
    ),
    (
        "r2 change 5: TLS suppress_ragged_eofs left True",
        "transport",
        '                    kwargs["suppress_ragged_eofs"] = False\n',
        '                    kwargs["suppress_ragged_eofs"] = True\n',
    ),
    (
        "r2 change 6: broken run allowed to continue",
        "transport",
        (
            "            if self._run_broken:\n"
            "                raise FetchError(RUN_BROKEN)\n"
        ),
        (
            "            if False:\n"
            "                raise FetchError(RUN_BROKEN)\n"
        ),
    ),
    (
        "r2 change 6b: clock/record fault in send ignored instead of RUN_BROKEN",
        "transport",
        (
            "        if broken:\n"
            "            self._run_broken = True\n"
            "            raise FetchError(RUN_BROKEN)\n"
            "        return _SendOutcome(\n"
        ),
        (
            "        if False:\n"
            "            self._run_broken = True\n"
            "            raise FetchError(RUN_BROKEN)\n"
            "        return _SendOutcome(\n"
        ),
    ),
    (
        "r2 change 7a (N1): last body piece retained in frame",
        "transport",
        "            del chunk, chunk_bytes, chunks\n",
        "            pass\n",
    ),
    (
        "r2 change 7b (N4): backslash accepted in listed path",
        "transport",
        '    if " " in path or "#" in path or "\\\\" in path:\n',
        '    if " " in path or "#" in path:\n',
    ),
    (
        "r3 G1: lookup wait omits deadline bound",
        "transport",
        (
            "    finished = lookup_done.wait(timeout=remaining_lookup)\n"
            "    if not finished:\n"
            "        raise SendDeadlineExceeded()\n"
            "    err_exc = lookup_error[0]\n"
            "    if err_exc is not None and not isinstance(err_exc, Exception):\n"
            "        raise err_exc\n"
            "    if time.monotonic() - start_mono >= request_deadline_seconds:\n"
            "        raise SendDeadlineExceeded()\n"
        ),
        (
            "    finished = lookup_done.wait()\n"
            "    err_exc = lookup_error[0]\n"
            "    if err_exc is not None and not isinstance(err_exc, Exception):\n"
            "        raise err_exc\n"
            "    if False:\n"
            "        raise SendDeadlineExceeded()\n"
        ),
    ),
    (
        "r3 G2: malformed listed path '//' accepted",
        "transport",
        (
            '    if path.startswith("//"):\n'
            "        return False\n"
            "    try:\n"
            "        parsed = urllib.parse.urlsplit(path)\n"
            "        parsed_unquoted = urllib.parse.urlsplit(urllib.parse.unquote(path))\n"
            "    except ValueError:\n"
            "        return False\n"
            "    if parsed.scheme or parsed.netloc or parsed_unquoted.scheme or parsed_unquoted.netloc:\n"
            "        return False\n"
        ),
        "    if False:\n        return False\n",
    ),
    (
        "r3 G4 (M38): robots group not ended on Allow/Disallow/Request-rate",
        "transport",
        (
            '            elif field_name in ("disallow", "allow", "request-rate"):\n'
            "                if state != 0:\n"
            "                    state = 2\n"
        ),
        (
            '            elif field_name in ("disallow", "allow", "request-rate"):\n'
            "                if state != 0:\n"
            "                    pass\n"
        ),
    ),
    (
        "r3 G4 (#42/M01 recheck): socket reader omits pre-read deadline check",
        "transport",
        (
            "        time_left = self.request_deadline_seconds - elapsed\n"
            "        if time_left <= 0:\n"
            "            raise SendDeadlineExceeded()\n"
        ),
        (
            "        time_left = self.request_deadline_seconds - elapsed\n"
            "        if False:\n"
            "            raise SendDeadlineExceeded()\n"
        ),
    ),
    (
        "r5 R5.1 (was r4 R1): step-1 unquote omitted (encoded-separator refusal removed)",
        "transport",
        "    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(path))\n",
        "    parsed_url = urllib.parse.urlparse(path)\n",
    ),
    (
        "r4 R2: malformed robots raise moved back inside except ValueError",
        "transport",
        (
            "        parse_ok = True\n"
            "        try:\n"
            "            parser.parse(sanitized_lines)\n"
            "        except ValueError:\n"
            "            parse_ok = False\n"
            "        if not parse_ok:\n"
            "            self._close_host(host, ROBOTS_UNREADABLE)\n"
            "            raise FetchError(ROBOTS_UNREADABLE)\n"
        ),
        (
            "        try:\n"
            "            parser.parse(sanitized_lines)\n"
            "        except ValueError:\n"
            "            self._close_host(host, ROBOTS_UNREADABLE)\n"
            "            raise FetchError(ROBOTS_UNREADABLE)\n"
        ),
    ),
    (
        "r5 R5.1 (was r4 R1b): step-1 check omits lowercase hex digits",
        "transport",
        "    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(path))\n",
        '    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(re.sub(r"%([0-9a-f]{2})", lambda m: "%25" + m.group(1), path)))\n',
    ),
    (
        "r5 R5.1 (was r4 R1c): step-1 check omits query and percent delimiters",
        "transport",
        "    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(path))\n",
        '    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(re.sub(r"(?i)%(3[fd]|26|25)", lambda m: "%25" + m.group(0)[1:], path)))\n',
    ),
    (
        "r4 R2b: _TimedCountingRawReader raises SendDeadlineExceeded inside except",
        "transport",
        (
            "        try:\n"
            "            n = self._raw.readinto(buffer)\n"
            "        except (TimeoutError, socket.timeout):\n"
            "            del buffer\n"
            "            if not capped:\n"
            "                raise\n"
            "            timed_out_capped = True\n"
            "        if timed_out_capped:\n"
            "            raise SendDeadlineExceeded()\n"
        ),
        (
            "        try:\n"
            "            n = self._raw.readinto(buffer)\n"
            "        except (TimeoutError, socket.timeout):\n"
            "            del buffer\n"
            "            if not capped:\n"
            "                raise\n"
            "            raise SendDeadlineExceeded()\n"
        ),
    ),
    (
        "r5 R5.1: step-1 rule check removed",
        "transport",
        (
            "    if step1_path != path:\n"
            "        return False\n"
        ),
        (
            "    if False:\n"
            "        return False\n"
        ),
    ),
    (
        "r5 R5.1: step-1 rule replaced by round-4 list of eight",
        "transport",
        (
            "    if step1_path != path:\n"
            "        return False\n"
        ),
        (
            '    if any(int(m.group(1), 16) in frozenset(b"/?#&=;%\\\\") for m in re.finditer(r"%([0-9a-fA-F]{2})", path)):\n'
            "        return False\n"
        ),
    ),
    (
        "r5 R5.1: step-1 computed without re-parse (unquote only)",
        "transport",
        (
            "    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(path))\n"
            "    return urllib.parse.urlunparse(\n"
            '        ("", "", parsed_url.path, parsed_url.params, parsed_url.query, parsed_url.fragment)\n'
            "    )\n"
        ),
        "    return urllib.parse.unquote(path)\n",
    ),
    (
        "r5 R5.3: X24 check catch widened back to Exception",
        "test",
        (
            "        except ValueError as exc:\n"
            '            self.fail(f"uncoded exception escaped: {type(exc).__name__}")\n'
        ),
        (
            "        except Exception as exc:\n"
            '            self.fail(f"uncoded exception escaped: {type(exc).__name__}")\n'
        ),
    ),
    (
        "R2 Q5: lookup wait has no bound, later deadline check kept",
        "transport",
        "    finished = lookup_done.wait(timeout=remaining_lookup)\n",
        "    finished = lookup_done.wait()\n",
    ),
    (
        "R3 GAP 1: handshake timeout handed back 2 s late",
        "transport",
        "            error_cls = SendTimeout\n",
        (
            "            __import__('time').sleep(2.0)\n"
            "            error_cls = SendTimeout\n"
        ),
    ),
    (
        "R3 GAP 1: body deadline stop handed back 2 s late",
        "transport",
        "            err = error_cls()\n",
        (
            "            if headers_received and error_cls is SendDeadlineExceeded:\n"
            "                __import__('time').sleep(2.0)\n"
            "            err = error_cls()\n"
        ),
    ),
    (
        "R3 GAP 1: 2 s wait between the TCP connect and the TLS handshake",
        "transport",
        "            sock.connect(sa)\n",
        (
            "            sock.connect(sa)\n"
            "            __import__('time').sleep(2.0)\n"
        ),
    ),
    (
        "R3 GAP 1: cut-off lookup handed back 2 s late",
        "transport",
        "    if not finished:\n",
        (
            "    if not finished:\n"
            "        __import__('time').sleep(2.0)\n"
        ),
    ),
    (
        "R3 GAP 1: lookup wait 2 s longer than the time left",
        "transport",
        "    finished = lookup_done.wait(timeout=remaining_lookup)\n",
        "    finished = lookup_done.wait(timeout=remaining_lookup + 2.0)\n",
    ),
    (
        "R3 GAP 1: failed lookup handed over 2 s late by its own thread",
        "transport",
        "            lookup_error[0] = exc\n",
        (
            "            __import__('time').sleep(2.0)\n"
            "            lookup_error[0] = exc\n"
        ),
    ),
    (
        "R3 s684a GAP 1: socket time limit 2 s too long, set before the connect",
        "transport",
        "                sock.settimeout(timeout)\n",
        "                sock.settimeout(timeout + 2.0)\n",
    ),
    (
        "R3 s684a GAP 1: socket time limit raised by 2 s just before the TLS handshake",
        "transport",
        "                    kwargs[\"suppress_ragged_eofs\"] = False\n",
        (
            "                    kwargs[\"suppress_ragged_eofs\"] = False\n"
            "                    args[0].settimeout(timeout_seconds + 2.0)\n"
        ),
    ),
)


def _load_test_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _compile_in_memory(source: str, module_name: str, origin_path: Path) -> types.ModuleType:
    mod = types.ModuleType(module_name)
    mod.__file__ = str(origin_path)
    sys.modules[module_name] = mod
    code_obj = compile(source, str(origin_path), "exec")
    exec(code_obj, mod.__dict__)
    return mod


def _filter_suite(suite: unittest.TestSuite, *, exclude_prefixes: tuple[str, ...]) -> unittest.TestSuite:
    filtered = unittest.TestSuite()
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            sub = _filter_suite(item, exclude_prefixes=exclude_prefixes)
            if sub.countTestCases() > 0:
                filtered.addTest(sub)
        else:
            method_name = getattr(item, "_testMethodName", "")
            if not any(method_name.startswith(prefix) for prefix in exclude_prefixes):
                filtered.addTest(item)
    return filtered


class _NamedResult(unittest.TextTestResult):
    """Notes the name of every test that starts, so the runner can say WHICH tests ran."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.started_names: list[str] = []

    def startTest(self, test) -> None:
        self.started_names.append(_test_id(test))
        super().startTest(test)


def _run_suite(
    test_mod: types.ModuleType,
    *,
    failfast: bool,
    exclude_prefixes: tuple[str, ...] = (),
) -> _NamedResult:
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_mod)
    if exclude_prefixes:
        suite = _filter_suite(suite, exclude_prefixes=exclude_prefixes)
    runner = unittest.TextTestRunner(
        stream=io.StringIO(),
        failfast=failfast,
        verbosity=0,
        resultclass=_NamedResult,
    )
    return runner.run(suite)


def _test_id(test_case: object) -> str:
    base_id = test_case.id().split(" ", 1)[0]
    parts = base_id.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return base_id


def _is_tripwire_failure(tb_text: str) -> bool:
    lines = [ln.strip() for ln in tb_text.splitlines() if ln.strip()]
    if not lines:
        return False
    exc_type = lines[-1].split(":", 1)[0].strip()
    return exc_type.rsplit(".", 1)[-1] in ("Tripped", "NetworkTripwireError")


def _split_failures_and_errors(
    result: unittest.TestResult,
) -> tuple[list[tuple[object, str]], list[tuple[object, str]]]:
    assertion_failures: list[tuple[object, str]] = []
    errors: list[tuple[object, str]] = list(result.errors)
    for test_case, tb_text in result.failures:
        if _is_tripwire_failure(tb_text):
            errors.append((test_case, tb_text))
        else:
            assertion_failures.append((test_case, tb_text))
    return assertion_failures, errors


def _name_mismatch(label: str, ran: Sequence[str]) -> str | None:
    """None when exactly the pinned tests ran, each once; otherwise which are missing or extra."""
    want, got = Counter(_EXPECTED_TEST_NAMES[label]), Counter(ran)
    if want == got:
        return None
    missing = ",".join(sorted((want - got).elements())) or "none"
    extra = ",".join(sorted((got - want).elements())) or "none"
    return f"missing={missing} extra={extra}"


def _first_item_name(items: Sequence[tuple[object, str]]) -> str:
    if not items:
        return "none"
    return _test_id(items[0][0])


def _verify_tripwire_isolated(label: str, mod: types.ModuleType) -> str | None:
    import socket

    if label == "main":
        expected = {
            "socket.socket.connect": (socket.socket.connect, getattr(mod, "_tripwire_connect", None)),
            "socket.socket.connect_ex": (socket.socket.connect_ex, getattr(mod, "_tripwire_connect_ex", None)),
            "socket.create_connection": (socket.create_connection, getattr(mod, "_tripwire_create_connection", None)),
            "socket.getaddrinfo": (socket.getaddrinfo, getattr(mod, "_tripwire_getaddrinfo", None)),
            "socket.gethostbyname": (socket.gethostbyname, getattr(mod, "_tripwire_gethostbyname", None)),
        }
    else:
        trip_fn = getattr(mod, "_trip", None)
        expected = {
            "socket.socket.connect": (socket.socket.connect, trip_fn),
            "socket.socket.connect_ex": (socket.socket.connect_ex, trip_fn),
            "socket.create_connection": (socket.create_connection, trip_fn),
            "socket.getaddrinfo": (socket.getaddrinfo, trip_fn),
            "socket.gethostbyname": (socket.gethostbyname, trip_fn),
        }
    for name, (actual, want) in expected.items():
        if want is None or actual is not want:
            return f"{name} mismatched for {label}"
    return None


def _run_child_suite(label: str, mutant_id: int, failfast: bool) -> int:
    suite_path = _SUITE_PATHS[label]
    if mutant_id == 0:
        transport_src = _TRANSPORT_PATH.read_text(encoding="utf-8")
        test_mod = _load_test_module(suite_path, f"_child_suite_{label}")
        test_mod.T = _compile_in_memory(
            transport_src,
            "_scraper_fetch_transport_clean_control",
            _TRANSPORT_PATH,
        )
    else:
        _name, target_kind, old, new = MUTANTS[mutant_id - 1]
        if target_kind == "transport":
            transport_src = _TRANSPORT_PATH.read_text(encoding="utf-8")
            count = transport_src.count(old)
            if count != 1:
                print(f"BAD_PATTERN {count}", flush=True)
                return _STATUS_EXIT_CODES["BAD_PATTERN"]
            mutated_src = transport_src.replace(old, new, 1)
            try:
                mut_mod = _compile_in_memory(
                    mutated_src,
                    f"_fetch_transport_mutant_{mutant_id}",
                    _TRANSPORT_PATH,
                )
            except SyntaxError as exc:
                print(f"SYNTAX_ERROR {exc}", flush=True)
                return _STATUS_EXIT_CODES["SYNTAX_ERROR"]
            test_mod = _load_test_module(suite_path, f"_child_suite_{label}")
            test_mod.T = mut_mod
        else:
            if label != "main":
                print(f"PASS {_EXPECTED_EXECUTED[label]}", flush=True)
                return _STATUS_EXIT_CODES["PASS"]
            test_src = _TEST_PATH.read_text(encoding="utf-8")
            count = test_src.count(old)
            if count != 1:
                print(f"BAD_PATTERN {count}", flush=True)
                return _STATUS_EXIT_CODES["BAD_PATTERN"]
            mutated_src = test_src.replace(old, new, 1)
            try:
                test_mod = _compile_in_memory(
                    mutated_src,
                    f"_fetch_transport_test_mutant_{mutant_id}",
                    _TEST_PATH,
                )
            except SyntaxError as exc:
                print(f"SYNTAX_ERROR {exc}", flush=True)
                return _STATUS_EXIT_CODES["SYNTAX_ERROR"]

    leak = _verify_tripwire_isolated(label, test_mod)
    if leak is not None:
        print(f"TRIPWIRE_LEAK {leak}", flush=True)
        return _STATUS_EXIT_CODES["TRIPWIRE_LEAK"]

    exclude = ("test_GAP3_",) if label == "s553a" else ()
    res = _run_suite(test_mod, failfast=failfast, exclude_prefixes=exclude)

    leak_after = _verify_tripwire_isolated(label, test_mod)
    if leak_after is not None:
        print(f"TRIPWIRE_LEAK {leak_after}", flush=True)
        return _STATUS_EXIT_CODES["TRIPWIRE_LEAK"]

    executed = res.testsRun - len(res.skipped)
    assertion_failures, errors = _split_failures_and_errors(res)
    if errors:
        first = _first_item_name(errors)
        print(f"TEST_ERROR {executed} {first}", flush=True)
        return _STATUS_EXIT_CODES["TEST_ERROR"]
    if res.skipped:
        first = _first_item_name(res.skipped)
        print(f"UNAVAILABLE {executed} {first}", flush=True)
        return _STATUS_EXIT_CODES["UNAVAILABLE"]
    if res.unexpectedSuccesses:
        first = _test_id(res.unexpectedSuccesses[0])
        print(f"UNEXPECTED_SUCCESS {executed} {first}", flush=True)
        return _STATUS_EXIT_CODES["UNEXPECTED_SUCCESS"]
    if assertion_failures:
        first = _first_item_name(assertion_failures)
        print(f"FAIL {executed} {first}", flush=True)
        return _STATUS_EXIT_CODES["FAIL"]
    wrong_names = _name_mismatch(label, res.started_names)
    if wrong_names is not None:
        print(f"NAME_MISMATCH {executed} {wrong_names}", flush=True)
        return _STATUS_EXIT_CODES["NAME_MISMATCH"]
    expected_executed = _EXPECTED_EXECUTED[label]
    if executed != expected_executed:
        print(f"COUNT_MISMATCH {executed} expected={expected_executed}", flush=True)
        return _STATUS_EXIT_CODES["COUNT_MISMATCH"]
    xfail_ids = frozenset(_test_id(t) for t, _ in res.expectedFailures)
    expected_xfails = _EXPECTED_XFAIL_IDS[label]
    if xfail_ids != expected_xfails:
        got_str = ",".join(sorted(xfail_ids)) or "none"
        print(f"XFAIL_MISMATCH {executed} got={got_str}", flush=True)
        return _STATUS_EXIT_CODES["XFAIL_MISMATCH"]
    print(f"PASS {executed}", flush=True)
    return _STATUS_EXIT_CODES["PASS"]


def _invoke_child(label: str, mutant_id: int, *, failfast: bool) -> tuple[str, int, str]:
    cmd = [
        sys.executable,
        str(_THIS_PATH),
        "--child-suite",
        label,
        "--mutant-id",
        str(mutant_id),
    ]
    if failfast:
        cmd.append("--failfast")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=75,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return ("TIMEOUT", 0, "child timed out")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    parts = last.split(" ", 2)
    if not parts or parts[0] not in _STATUS_EXIT_CODES:
        detail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()[-1:]
        return ("ERROR", 0, detail[0] if detail else f"rc={proc.returncode}")
    status = parts[0]
    expected_rc = _STATUS_EXIT_CODES[status]
    if proc.returncode != expected_rc:
        return ("PROTOCOL_ERROR", 0, f"status={status} disagreed with rc={proc.returncode}")
    if status == "PASS":
        if len(parts) < 2 or not parts[1].isdigit():
            return ("PROTOCOL_ERROR", 0, f"malformed PASS line: {last}")
        return ("PASS", int(parts[1]), "")
    if status == "FAIL":
        if len(parts) < 3 or not parts[1].isdigit() or not parts[2] or parts[2] == "none":
            return ("PROTOCOL_ERROR", 0, f"malformed FAIL line: {last}")
        return ("FAIL", int(parts[1]), parts[2])
    if len(parts) >= 2 and parts[1].isdigit():
        return (status, int(parts[1]), parts[2] if len(parts) > 2 else "")
    return (status, 0, " ".join(parts[1:]))


def _unconfirmed_kill(label: str, mutant_id: int, failed_test: str) -> str | None:
    """Rerun a failure before it counts as a kill (Beta R2 Q5). The same suite, with the same
    options, must pass on the clean source and then fail again on the mutant at the same test.
    Returns None when it does, otherwise the text of the problem."""
    clean_status, _count, clean_detail = _invoke_child(label, 0, failfast=True)
    again_status, _count, again_detail = _invoke_child(label, mutant_id, failfast=True)
    if clean_status == "PASS" and again_status == "FAIL" and again_detail == failed_test:
        return None
    clean_note = clean_status if not clean_detail else f"{clean_status}:{clean_detail}"
    again_note = again_status if not again_detail else f"{again_status}:{again_detail}"
    return f"{label}:UNCONFIRMED:{failed_test} (clean_replay={clean_note}, mutant_replay={again_note})"


def _run_clean_control() -> bool:
    counts: list[str] = []
    for label in _SUITE_ORDER:
        status, run_count, detail = _invoke_child(label, 0, failfast=False)
        if status != "PASS":
            if status == "UNAVAILABLE":
                print(
                    f"clean control ({label}): UNAVAILABLE ({run_count} executed, skipped={detail})",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                first = detail if status == "FAIL" else f"{status}:{detail}"
                print(
                    f"clean control ({label}): FAILED ({run_count} run, first={first})",
                    file=sys.stderr,
                    flush=True,
                )
            return False
        counts.append(f"{label}={run_count}")
    print(f"clean control: GREEN ({', '.join(counts)})", flush=True)
    return True


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated mutation runner for scraper_fetch_transport.")
    parser.add_argument("--clean-only", action="store_true", help="Run clean control only and exit.")
    parser.add_argument(
        "--mutants",
        nargs=2,
        type=int,
        metavar=("FIRST", "LAST"),
        help="Inclusive 1-based range of mutant IDs to run.",
    )
    parser.add_argument("--child-suite", choices=_SUITE_ORDER, help=argparse.SUPPRESS)
    parser.add_argument("--mutant-id", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--failfast", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.clean_only and args.mutants is not None:
        parser.error("--clean-only and --mutants cannot be combined")
    if args.mutants is not None:
        first, last = args.mutants
        if first < 1 or last < first or last > len(MUTANTS):
            parser.error(f"--mutants range must satisfy 1 <= FIRST <= LAST <= {len(MUTANTS)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.child_suite is not None:
        return _run_child_suite(args.child_suite, args.mutant_id, args.failfast)

    if not _run_clean_control():
        return 1
    if args.clean_only:
        return 0

    if args.mutants is not None:
        first, last = args.mutants
    else:
        first, last = 1, len(MUTANTS)

    transport_src = _TRANSPORT_PATH.read_text(encoding="utf-8")
    test_src = _TEST_PATH.read_text(encoding="utf-8")

    any_problem = False
    for idx in range(first, last + 1):
        name, target_kind, old, new = MUTANTS[idx - 1]
        src = transport_src if target_kind == "transport" else test_src
        origin = _TRANSPORT_PATH if target_kind == "transport" else _TEST_PATH
        count = src.count(old)
        if count != 1:
            print(f"#{idx} {name}: BAD_PATTERN (matched {count} times, expected 1)", flush=True)
            any_problem = True
            continue
        mutated_src = src.replace(old, new, 1)
        try:
            compile(mutated_src, str(origin), "exec")
        except SyntaxError as exc:
            print(f"#{idx} {name}: SYNTAX_ERROR ({exc})", flush=True)
            any_problem = True
            continue

        killed_by: str | None = None
        problem_detail: str | None = None
        target_suites = _SUITE_ORDER if target_kind == "transport" else ("main",)
        for label in target_suites:
            status, _run_count, detail = _invoke_child(label, idx, failfast=True)
            if status == "FAIL":
                problem_detail = _unconfirmed_kill(label, idx, detail)
                if problem_detail is None:
                    killed_by = f"{label}:{detail}"
                break
            if status == "TEST_ERROR":
                clean_status, _clean_count, clean_detail = _invoke_child(label, 0, failfast=True)
                clean_note = clean_status if not clean_detail else f"{clean_status}:{clean_detail}"
                problem_detail = f"{label}:TEST_ERROR:{detail} (clean_replay={clean_note})"
                break
            if status != "PASS":
                problem_detail = f"{label}:{status}:{detail}"
                break

        declared = _DECLARED_EQUIVALENTS.get(idx)
        if declared is not None and declared[0] != name:
            print(f"#{idx} {name}: PROBLEM (declared equivalent names {declared[0]!r}, row differs)", flush=True)
            any_problem = True
        elif problem_detail is not None:
            print(f"#{idx} {name}: PROBLEM ({problem_detail})", flush=True)
            any_problem = True
        elif declared is not None and killed_by is not None:
            print(
                f"#{idx} {name}: PROBLEM (declared equivalent but KILLED by {killed_by}; remove the declaration)",
                flush=True,
            )
            any_problem = True
        elif declared is not None:
            print(f"#{idx} {name}: SURVIVED, declared equivalent ({declared[1]})", flush=True)
        elif killed_by is None:
            print(f"#{idx} {name}: SURVIVED (none)", flush=True)
            any_problem = True
        else:
            print(f"#{idx} {name}: killed ({killed_by})", flush=True)

    return 1 if any_problem else 0


if __name__ == "__main__":
    raise SystemExit(main())
