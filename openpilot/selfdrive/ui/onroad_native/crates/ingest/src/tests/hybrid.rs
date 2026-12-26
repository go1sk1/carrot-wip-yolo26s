use super::{Bench, Service};
use crate::log_capnp::model_data_v2::meta_data::NooBackend;
use model::NooState::{Active, Checking, Inactive};

fn send(bench: &mut Bench, valid: bool, map: bool) {
    bench.send_marked(Service::ModelV2, valid, |e| {
        let mut meta = e.init_model_v2().init_meta();
        meta.set_noo_backend(NooBackend::JetsonNative);
        meta.set_noo_map_present(map);
    });
}

#[test]
fn native_noo_requires_a_live_map_and_recovers_on_three_distinct_messages() {
    let mut bench = Bench::driving();
    send(&mut bench, true, false);
    assert_eq!(bench.next().hybrid.noo, Some(Inactive));
    send(&mut bench, true, true);
    assert_eq!(bench.next().hybrid.noo, Some(Active));
    send(&mut bench, true, false);
    assert_eq!(bench.next().hybrid.noo, Some(Checking));
    send(&mut bench, true, true);
    assert_eq!(bench.next().hybrid.noo, Some(Checking));
    for _ in 0..5 {
        assert_eq!(bench.next().hybrid.noo, Some(Checking));
    }
    for expected in [Checking, Checking, Active] {
        send(&mut bench, true, true);
        assert_eq!(bench.next().hybrid.noo, Some(expected));
    }
    send(&mut bench, false, true);
    assert_eq!(bench.next().hybrid.noo, Some(Inactive));
    send(&mut bench, true, false);
    assert_eq!(bench.after(1_000_000_000).hybrid.noo, Some(Inactive));
    bench.send(Service::ModelV2, |e| {
        e.init_model_v2();
    });
    assert_eq!(bench.next().hybrid.noo, None);
}
