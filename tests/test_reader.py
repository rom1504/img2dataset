from img2dataset.reader import Reader
import bz2
import gzip
import lzma
import os
from fixtures import generate_input_file, setup_fixtures
import pytest
import math
import time
import gc
import psutil
import pandas as pd


def read_url_shards(url_list, input_format, tmp_path):
    reader = Reader(
        url_list=str(url_list),
        input_format=input_format,
        url_col="url",
        caption_col=None,
        verify_hash_col=None,
        verify_hash_type=None,
        save_additional_columns=None,
        number_sample_per_shard=1,
        done_shards=[],
        tmp_path=str(tmp_path),
    )
    return [(shard_id, pd.read_feather(path)["url"].tolist()) for shard_id, path in reader]


@pytest.mark.parametrize(
    "input_format,filename,contents,compress",
    [
        ("csv", "list.csv.bz2", b"url\nfirst\nsecond\n", bz2.compress),
        ("jsonl.xz", "list.jsonl.xz", b'{"url": "first"}\n{"url": "second"}\n', lzma.compress),
        ("txt.gz", "no-extension", b"first\nsecond\n", gzip.compress),
    ],
)
def test_compressed_file(input_format, filename, contents, compress, tmp_path):
    path = tmp_path / filename
    path.write_bytes(compress(contents))
    assert read_url_shards(path, input_format, tmp_path) == [(0, ["first"]), (1, ["second"])]


def test_compressed_directory(tmp_path):
    folder = tmp_path / "lists"
    folder.mkdir()
    (folder / "b.txt.bz2").write_bytes(bz2.compress(b"second\n"))
    (folder / "a.txt.bz2").write_bytes(bz2.compress(b"first\n"))
    (folder / "uncompressed.txt").write_text("other\n")
    assert read_url_shards(folder, "txt.bz2", tmp_path) == [(0, ["first"]), (1, ["second"])]


def current_memory_usage():
    return psutil.Process().memory_info().rss / 1024 / 1024


@pytest.mark.parametrize(
    "input_format",
    [
        "txt",
        "txt.gz",
        "csv",
        "csv.gz",
        "tsv",
        "tsv.gz",
        "json",
        "json.gz",
        "jsonl",
        "jsonl.gz",
        "parquet",
    ],
)
def test_reader(input_format, tmp_path):
    """Tests whether Reader class works as expected."""
    expected_count = 10**5 + 5312
    test_folder = str(tmp_path)
    test_list = setup_fixtures(count=expected_count)
    prefix = input_format + "_"
    url_list_name = os.path.join(test_folder, prefix + "url_list")
    url_list_name = generate_input_file(input_format, url_list_name, test_list)

    tmp_path = os.path.join(test_folder, prefix + "tmp")
    os.mkdir(tmp_path)

    done_shards = [0, 1, 2, 3]
    batch_size = 1000
    reader = Reader(
        url_list=url_list_name,
        input_format=input_format,
        url_col="url",
        caption_col=None if input_format in ["txt", "txt.gz"] else "caption",
        verify_hash_col=None,
        verify_hash_type=None,
        save_additional_columns=None,
        number_sample_per_shard=batch_size,
        done_shards=done_shards,
        tmp_path=test_folder,
    )

    if input_format in ["txt", "txt.gz"]:
        assert reader.column_list == ["url"]
    else:
        assert reader.column_list == ["caption", "url"]
    last_shard_num = math.ceil(expected_count / batch_size) - 1

    total_sample_count = 0
    start_time = time.time()
    initial_memory_usage = current_memory_usage()
    for i, (shard_id, shard_path) in enumerate(reader):
        incremental_shard_id = len(done_shards) + i
        assert incremental_shard_id == shard_id
        shard_df = pd.read_feather(shard_path)
        shard = list(enumerate(shard_df[reader.column_list].to_records(index=False).tolist()))
        total_sample_count += len(shard)
        if last_shard_num == incremental_shard_id:
            assert len(shard) <= batch_size
        else:
            assert len(shard) == batch_size

        begin_expected = incremental_shard_id * batch_size
        end_expected = (incremental_shard_id + 1) * batch_size

        expected_shard = list(enumerate(test_list[begin_expected:end_expected]))
        if input_format in ["txt", "txt.gz"]:
            expected_shard = [(i, (url,)) for i, (_, url) in expected_shard]
        assert shard == expected_shard
        current_usage = current_memory_usage()
        assert current_usage - initial_memory_usage < 100
        del expected_shard
        del shard

    del reader

    assert total_sample_count == expected_count - batch_size * len(done_shards)

    total_time = time.time() - start_time
    print("Total time:", total_time)
    assert total_time <= 1.0

    gc.collect()

    final_memory_usage = current_memory_usage()
    assert final_memory_usage - initial_memory_usage < 100
