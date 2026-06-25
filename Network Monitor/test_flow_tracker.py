# test_flow_tracker.py

import logging
logging.basicConfig(level=logging.INFO)

from core.flow_tracker import FlowTracker

LOCAL_IP = "192.168.0.102"

def test_basic_direction_accounting():
    """Outbound and inbound bytes must land in different buckets."""
    tracker = FlowTracker(local_ip=LOCAL_IP)

    # Outbound: local -> remote (request)
    tracker.add_packet(
        src_ip=LOCAL_IP, src_port=51000,
        dst_ip="142.250.80.46", dst_port=443,
        protocol="TCP", size_bytes=500
    )

    # Inbound: remote -> local (response, SAME conversation)
    tracker.add_packet(
        src_ip="142.250.80.46", src_port=443,
        dst_ip=LOCAL_IP, dst_port=51000,
        protocol="TCP", size_bytes=20000
    )

    flows = tracker.get_active_flows()
    assert len(flows) == 1, f"Expected 1 flow, got {len(flows)}"

    flow = flows[0]
    assert flow.bytes_sent == 500, f"bytes_sent wrong: {flow.bytes_sent}"
    assert flow.bytes_recv == 20000, f"bytes_recv wrong: {flow.bytes_recv}"
    assert flow.remote_ip == "142.250.80.46"
    assert flow.remote_port == 443

    print("✅ test_basic_direction_accounting PASSED")
    print(f"   sent={flow.bytes_sent} recv={flow.bytes_recv} "
          f"remote={flow.remote_ip}:{flow.remote_port}")


def test_no_duplicate_flow_for_response():
    """Request and response must collapse to ONE key, not two."""
    tracker = FlowTracker(local_ip=LOCAL_IP)

    tracker.add_packet(
        src_ip=LOCAL_IP, src_port=51000,
        dst_ip="1.1.1.1", dst_port=443,
        protocol="TCP", size_bytes=100
    )
    tracker.add_packet(
        src_ip="1.1.1.1", src_port=443,
        dst_ip=LOCAL_IP, dst_port=51000,
        protocol="TCP", size_bytes=100
    )
    tracker.add_packet(
        src_ip=LOCAL_IP, src_port=51000,
        dst_ip="1.1.1.1", dst_port=443,
        protocol="TCP", size_bytes=100
    )

    flows = tracker.get_active_flows()
    assert len(flows) == 1, f"Expected 1 flow, got {len(flows)} — duplicate keying bug!"

    flow = flows[0]
    assert flow.packets_sent == 2
    assert flow.packets_recv == 1

    print("✅ test_no_duplicate_flow_for_response PASSED")
    print(f"   {len(flows)} flow(s), packets_sent={flow.packets_sent}, "
          f"packets_recv={flow.packets_recv}")


def test_multiple_distinct_flows():
    """Different remote ports/IPs must NOT collapse together."""
    tracker = FlowTracker(local_ip=LOCAL_IP)

    tracker.add_packet(
        src_ip=LOCAL_IP, src_port=51000,
        dst_ip="142.250.80.46", dst_port=443,
        protocol="TCP", size_bytes=1000
    )
    tracker.add_packet(
        src_ip=LOCAL_IP, src_port=51001,
        dst_ip="142.250.80.46", dst_port=443,
        protocol="TCP", size_bytes=2000
    )
    tracker.add_packet(
        src_ip=LOCAL_IP, src_port=51000,
        dst_ip="151.101.1.69", dst_port=443,
        protocol="TCP", size_bytes=3000
    )

    flows = tracker.get_active_flows()
    assert len(flows) == 3, f"Expected 3 distinct flows, got {len(flows)}"

    print("✅ test_multiple_distinct_flows PASSED")
    print(f"   {len(flows)} distinct flows created correctly")


def test_attribution_uses_remote_ip_not_dst_ip():
    """
    Bug 3 regression test: for an INBOUND packet,
    dst_ip == local_ip. remote_ip must NOT equal local_ip.
    """
    tracker = FlowTracker(local_ip=LOCAL_IP)

    flow = tracker.add_packet(
        src_ip="93.184.216.34", src_port=80,
        dst_ip=LOCAL_IP, dst_port=52000,
        protocol="TCP", size_bytes=1500
    )

    assert flow.remote_ip == "93.184.216.34", (
        f"Bug 3 regression: remote_ip is wrong — "
        f"got {flow.remote_ip}, expected 93.184.216.34"
    )
    assert flow.remote_ip != LOCAL_IP

    print("✅ test_attribution_uses_remote_ip_not_dst_ip PASSED")
    print(f"   remote_ip correctly = {flow.remote_ip}")


def test_expiry_preserves_history():
    """Expired flows must move to history, not vanish."""
    tracker = FlowTracker(local_ip=LOCAL_IP, ttl_seconds=0.01)

    tracker.add_packet(
        src_ip=LOCAL_IP, src_port=51000,
        dst_ip="8.8.8.8", dst_port=53,
        protocol="UDP", size_bytes=64
    )

    import time
    time.sleep(0.05)

    expired = tracker.expire_stale_flows()
    assert len(expired) == 1
    assert len(tracker.get_active_flows()) == 0
    assert len(tracker.get_history()) == 1

    print("✅ test_expiry_preserves_history PASSED")


if __name__ == "__main__":
    test_basic_direction_accounting()
    test_no_duplicate_flow_for_response()
    test_multiple_distinct_flows()
    test_attribution_uses_remote_ip_not_dst_ip()
    test_expiry_preserves_history()
    print("\n🎯 ALL TESTS PASSED")