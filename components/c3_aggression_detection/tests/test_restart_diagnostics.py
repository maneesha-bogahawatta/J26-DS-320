import pytest
from src.restart_diagnostics import measure


def test_partition_at_boundary():
    rows=[dict(t=t,appearance=s,people=2,margin=1,actor='True',watch='False',proposal='False',warning='False')
          for t,s in [(5,.2),(7,.7),(9,.4),(9.5,.9),(10,1.)]]
    result=measure(rows,10.)
    assert result['earlier_peak']==.2 and result['target_peak']==.7
    assert result['actor']==result['pair']==2
    assert result['joint_support']==1 and result['warning']==0


def test_missing_history_is_not_a_negative():
    with pytest.raises(ValueError):
        measure([],6.)
