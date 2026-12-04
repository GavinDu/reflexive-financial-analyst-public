"""Independent v1.2.1 native order-record contract; no vectorbt installation."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_order_records as mod


def native(rows=2):
    a = np.zeros(rows, dtype=[('id','i8'),('col','i8'),('idx','i8'),('size','f8'),('price','f8'),('fees','f8'),('side','i8')])
    a['id']=np.arange(rows)
    a['col']=np.arange(rows)%2
    a['idx']=np.arange(rows)%3
    a['size']=2.
    a['price']=100.
    a['fees']=1.
    a['side']=np.arange(rows)%2
    return pd.DataFrame.from_records(a)


def check(records):
    return mod.validated_vectorbt_order_records(records,n_sessions=3,n_assets=2)


def test_pinned_native_shapes():
    data=native()
    original=data.copy(deep=True)
    idx,size,price,fee=check(data)
    assert idx.tolist()==[0,1]
    assert (size*price).tolist()==[200.,200.]
    assert fee.tolist()==[1.,1.]
    pd.testing.assert_frame_equal(data,original)


def test_empty_native_order_report():
    a,b,c,d=check(native(0))
    assert len(a)==len(b)==len(c)==len(d)==0


@pytest.mark.parametrize('field,bad',[
 ('id',[-1,1]),('id',[0,0]),('col',[0,2]),('col',[-1,0]),
 ('idx',[-1,1]),('idx',[0,3]),('side',[0,2]),('side',[-1,0]),
])
def test_invalid_native_identity_bounds(field,bad):
    df=native()
    df[field]=np.array(bad,dtype='int64')
    with pytest.raises(ValueError,match='identity, asset, session or side'):
        check(df)


@pytest.mark.parametrize('field,value',[
 ('idx',1.9),('idx','1'),('idx',True),('col',0.5),('col','0'),
 ('id',0.5),('side',False),('side','0'),
])
def test_never_coerce_native_integer_record_fields(field,value):
    df=native()
    df[field]=df[field].astype(object)
    df.at[0,field]=value
    with pytest.raises(ValueError,match=f'{field} must be int64'):
        check(df)


@pytest.mark.parametrize('field,value',[
 ('size','2'),('size',True),('price','100'),('price',True),
 ('fees','1'),('fees',False),
])
def test_never_coerce_native_numeric_economics(field,value):
    df=native()
    df[field]=df[field].astype(object)
    df.at[0,field]=value
    with pytest.raises(ValueError,match=f'{field} must be float64'):
        check(df)


@pytest.mark.parametrize('field,value',[
 ('size',0.),('size',-1.),('size',np.nan),('size',np.inf),
 ('price',0.),('price',-1.),('price',np.inf),('fees',-1.),('fees',np.nan),
])
def test_invalid_native_economics(field,value):
    df=native()
    df.at[0,field]=value
    with pytest.raises(ValueError,match='economic receipt invalid'):
        check(df)


@pytest.mark.parametrize('field', ['id','col','idx','size','price','fees','side'])
def test_missing_one_native_field_fails(field):
    with pytest.raises(ValueError,match='schema invalid'):
        check(native().drop(columns=[field]))


def test_extra_field_or_reordered_column_fails():
    df=native()
    df['forged']=True
    with pytest.raises(ValueError,match='schema invalid'):
        check(df)
    with pytest.raises(ValueError,match='schema invalid'):
        check(native()[list(reversed(native().columns))])


@pytest.mark.parametrize('bad', [0, True, 1.5, -1, 10_000_001])
def test_invalid_session_dimensions(bad):
    with pytest.raises(ValueError,match='dimensions'):
        mod.validated_vectorbt_order_records(native(), n_sessions=bad, n_assets=2)


@pytest.mark.parametrize('bad', [0, True, 1.5, -1, 10_001])
def test_invalid_asset_dimensions(bad):
    with pytest.raises(ValueError,match='dimensions'):
        mod.validated_vectorbt_order_records(native(), n_sessions=3, n_assets=bad)


def test_no_overflow_in_notional_attribution():
    df=native()
    df.at[0,'size']=1e308
    df.at[0,'price']=1e308
    with pytest.raises(ValueError,match='economic receipt invalid'):
        check(df)


def test_bounded_native_order_count(monkeypatch):
    monkeypatch.setattr(mod,'_MAX_VECTORBT_ORDER_ROWS',1)
    with pytest.raises(ValueError,match='schema invalid'):
        check(native())


def test_actual_pinned_vectorbt_native_records_compatible_with_boundary():
    """Runs only in pinned native CI; core pure unit job may skip vectorbt."""
    from importlib.metadata import version

    vbt = pytest.importorskip('vectorbt')
    assert version('vectorbt') == '1.2.1'
    from vectorbt.portfolio.enums import SizeType

    source = pd.DataFrame({
        'GLD': [100.0, 101.0, 102.0],
        'VOO': [200.0, 202.0, 204.0],
    }, index=pd.bdate_range('2026-11-09', periods=3, tz='UTC'))
    orders = pd.DataFrame(np.nan, index=source.index,
                          columns=source.columns)
    orders.iloc[1] = [0.25, 0.35]
    portfolio = vbt.Portfolio.from_orders(
        source, size=orders, size_type=SizeType.TargetPercent,
        price=source, fees=0.0005, init_cash=10_000.0,
        cash_sharing=True, group_by=True, call_seq='auto', seed=0,
    )
    raw = portfolio.orders.records
    idx, size, price, fee = mod.validated_vectorbt_order_records(
        raw, n_sessions=3, n_assets=2)
    assert len(idx) >= 1
    assert (idx == 1).all()
    assert (size > 0).all()
    assert (price > 0).all()
    assert (fee >= 0).all()
    assert raw.columns.tolist() == [
        'id', 'col', 'idx', 'size', 'price', 'fees', 'side',
    ]
