"""Convert the provided CSVs to compact parquet: features (float32) and text kept apart.
Writes work/ssl/data/{train,test}_feats.parquet and {train,test}_text.parquet."""
import sys, pyarrow as pa, pyarrow.csv as pc, pyarrow.parquet as pq, pyarrow.compute as pcp
SRC = '/home/nucrow/W/HiParis/Hickathon/Hi!ckathon-Challenge'
OUT = '/home/nucrow/W/HiParis/Hickathon/work/ssl/data'
for split in sys.argv[1:]:
    r = pc.open_csv(f'{SRC}/x_{split}_final.csv',
                    read_options=pc.ReadOptions(block_size=64 << 20),
                    convert_options=pc.ConvertOptions(column_types={'date': pa.string(), 'source': pa.string(), 'clean_text': pa.string(), 'id': pa.int64()}),
                    parse_options=pc.ParseOptions(newlines_in_values=True))
    fw = tw = None
    n = 0
    for b in r:
        cols = b.schema.names
        feat_cols = [c for c in cols if c not in ('clean_text', 'date', 'source', 'id')]
        ft = pa.table({'id': b['id'].cast(pa.int64()), 'source': b['source'], 'date': b['date'].cast(pa.string()),
                       **{c: b[c].cast(pa.float32()) for c in feat_cols}})
        tt = pa.table({'id': b['id'].cast(pa.int64()), 'clean_text': b['clean_text']})
        if fw is None:
            fw = pq.ParquetWriter(f'{OUT}/{split}_feats.parquet', ft.schema, compression='zstd')
            tw = pq.ParquetWriter(f'{OUT}/{split}_text.parquet', tt.schema, compression='zstd')
        fw.write_table(ft); tw.write_table(tt); n += len(ft)
    fw.close(); tw.close()
    print(split, n, 'rows', len(feat_cols), 'feature cols')
