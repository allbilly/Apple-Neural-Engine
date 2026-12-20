from silicon import oracle_rtl_coverage


def test_oracle_rtl_coverage_audit():
    rep = oracle_rtl_coverage.audit()
    assert rep['total_archives'] == 65
    assert rep['rtl_bit_exact_archives'] == 47
    assert rep['rtl_partial_or_unresolved_archives'] == 18
    assert rep['verified_bit_exact_words'] == 8867690
    assert rep['captured_batches'] == ['A', 'B', 'C', 'D']
    assert rep['blocked_batches'] == ['E']
    assert rep['experimental_qualified_count'] == 0
