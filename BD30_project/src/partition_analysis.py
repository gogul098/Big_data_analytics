"""RQ2/RQ4 preview: data movement and partition imbalance on Spark.

1. Loads the training images into Spark (binaryFile) and repartitions them into N partitions,
   reading shuffle bytes from the Spark status REST API -> input-data movement under
   Spark's default partitioning.
2. Compares default (DistributedSampler-style) and partition-aware assignments:
   per-worker cost imbalance (max/mean, CV) and class-distribution skew (Hellinger distance).
Run in env bd30-tdist:   python partition_analysis.py
"""
import json, os, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyspark.sql import SparkSession
from bd30.data import CocoSubset, default_partitions, partition_aware_partitions, partition_report

OUT = os.path.expanduser("~/bd30_results")
os.makedirs(OUT, exist_ok=True)
ds = CocoSubset(split="train2017")
res = {"assignment": {}, "spark_shuffle": {}}

for w in (2, 4, 8):
    res["assignment"][w] = {
        "default": partition_report(ds, default_partitions(len(ds), w, 30, 0)),
        "aware": partition_report(ds, partition_aware_partitions(ds, w, 30, 0))}
    print(w, "workers:", json.dumps(res["assignment"][w]))

spark = (SparkSession.builder.master("local[4]").appName("bd30-partition-analysis")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("WARN")
ui = spark.sparkContext.uiWebUrl
app = spark.sparkContext.applicationId
img_dir = os.path.join(ds.root, "train2017")
df = spark.read.format("binaryFile").load(f"file://{img_dir}/*.jpg")
print("input partitions after load:", df.rdd.getNumPartitions())
res["input_partitions"] = df.rdd.getNumPartitions()
res["input_bytes"] = int(df.selectExpr("sum(length) as b").collect()[0]["b"])


def stage_totals():
    st = json.load(urllib.request.urlopen(f"{ui}/api/v1/applications/{app}/stages"))
    return sum(s.get("shuffleWriteBytes", 0) for s in st), sum(s.get("shuffleReadBytes", 0) for s in st)

for n in (2, 4, 8):
    w0, r0 = stage_totals()
    t = time.time()
    sizes = df.repartition(n).rdd.mapPartitions(lambda it: [sum(1 for _ in it)]).collect()
    time.sleep(1)
    w1, r1 = stage_totals()
    res["spark_shuffle"][n] = {"shuffle_write_MB": (w1 - w0) / 1e6, "shuffle_read_MB": (r1 - r0) / 1e6,
                               "records_per_partition": sizes, "seconds": time.time() - t}
    print(n, "partitions:", res["spark_shuffle"][n])
spark.stop()
json.dump(res, open(os.path.join(OUT, "partition_analysis.json"), "w"), indent=2)
print("Saved", os.path.join(OUT, "partition_analysis.json"))
