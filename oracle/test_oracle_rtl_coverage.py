from silicon import oracle_rtl_coverage


def test_oracle_rtl_coverage_audit():
    rep = oracle_rtl_coverage.audit()
    assert rep['total_archives'] == 46
    assert rep['rtl_bit_exact_archives'] == 22
    assert rep['rtl_partial_or_unresolved_archives'] == 24
    assert rep['verified_bit_exact_words'] == 544896
    assert rep['captured_batches'] == ['A']
    assert rep['blocked_batches'] == ['B', 'C', 'D', 'E']
    assert rep['experimental_qualified_count'] == 0
