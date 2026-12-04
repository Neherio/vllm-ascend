# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_hybrid_connector as wire


@pytest.mark.parametrize("producer", ["", "dsv41_c2_mqa_blocked"])
@pytest.mark.parametrize("consumer", ["", "dsv41_c2_mqa_blocked"])
def test_cache_layout_agreement_precedes_address_exchange(monkeypatch, producer, consumer):
    metadata = wire.MooncakeAgentMetadata("source", 1, 128, [13], 8, [4352], (0, 0), [4352], cache_layout=producer)
    request = (wire.GET_META_MSG, consumer) if consumer else (wire.GET_META_MSG,)
    sock = Mock()
    sock.recv_multipart.side_effect = [[b"peer", b"", msgspec.msgpack.encode(request)], KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        wire.KVCacheSendingThread.run_busy_loop(SimpleNamespace(metadata=metadata), sock)
    reply = sock.send_multipart.call_args.args[0][-1]
    if producer == consumer:
        assert msgspec.msgpack.decode(reply, type=wire.MooncakeAgentMetadata) == metadata
        return

    receiver = Mock(cache_layout=consumer, decoder=msgspec.msgpack.Decoder(wire.MooncakeAgentMetadata))
    receiver.encoder = msgspec.msgpack.Encoder()
    monkeypatch.setattr(wire, "ensure_zmq_send", Mock())
    # Legacy P returns its normal, untagged reply to a new D.
    if not producer:
        reply = msgspec.msgpack.encode(metadata)
    else:
        assert reply == wire.KV_LAYOUT_MISMATCH
    monkeypatch.setattr(wire, "ensure_zmq_recv", lambda *args: reply)
    with pytest.raises(ValueError, match="enable_deepgemm_c2_blocked_pages"):
        wire.KVCacheRecvingThread._get_remote_metadata(receiver, "local", 1)
