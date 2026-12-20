from silicon import oracle_rtl_coverage


def test_oracle_rtl_coverage_audit():
    rep = oracle_rtl_coverage.audit()
    assert rep['total_archives'] == 73
    assert rep['rtl_bit_exact_archives'] == 47
    assert rep['rtl_partial_or_unresolved_archives'] == 26
    assert rep['diagnostic_archives'] == 1
    assert rep['timing_archives'] == 25
    assert rep['verified_bit_exact_words'] == 8867690
    assert rep['captured_batches'] == ['A', 'B', 'C', 'D']
    assert rep['blocked_batches'] == ['E']
    assert rep['experimental_qualified_count'] == 0
