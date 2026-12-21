# 22AIE312 Big Data Analytics: Lab Environment Setup

All labs (Ex1–Ex16) run inside **Ubuntu 24.04 on WSL**, matching the lab sheets.

| Tool | Version | Used in |
|---|---|---|
| Python + pandas/matplotlib | system python3 | Ex1 |
| OpenJDK | 17 | everything Java/Scala |
| Hadoop (HDFS, MapReduce) | 3.5.0, `hdfs://localhost:9000` | Ex2–Ex6 |
| Scala | 2.12.18 (SDKMAN) | Ex7 onward |
| Spark (RDD, SQL, MLlib, Streaming, GraphX) | 3.5.10, Scala 2.12 build, `/opt/spark` | Ex8–Ex13, Ex15, Ex16 |
| MongoDB + mongosh | 8.0 | Ex14 |

## Set up a new laptop

1. Copy this whole `big data_analytics` folder to the laptop (or sync it through OneDrive).
2. Right-click `setup\setup_windows.ps1` and choose **Run with PowerShell**.
   - If Ubuntu is missing, the script installs WSL + Ubuntu 24.04. Restart, open **Ubuntu 24.04** from Start, create a username/password, then run the script again.
   - The second run installs everything (10–20 min, about 1.5 GB download).
3. Open Ubuntu and run:
   ```bash
   bd-start     # starts SSH, HDFS (NameNode/DataNode/SecondaryNameNode) and MongoDB
   bd-check     # prints versions of every tool + running services
   ```

Alternative from inside Ubuntu: `cd "/mnt/c/.../big data_analytics/setup" && sudo bash setup_wsl.sh`

## BD-30 project (BigDL vs TorchDistributor)
`setup_windows.ps1` also runs `BD30_project/env/setup_bd30.sh`, which creates two conda environments
(`bd30-tdist`, `bd30-bigdl`). See `BD30_project/README.md`.

## Every lab session

```bash
bd-start            # once per session (after a reboot / wsl --shutdown)
...do the lab...
bd-stop             # optional
```
- HDFS web UI: http://localhost:9870
- MongoDB: `mongosh` (connects to mongodb://localhost:27017)
- GraphX (Ex16): bundled with Spark, so plain `spark-shell --master local[*]` works.
  If you want to follow the sheet exactly: `--packages org.apache.spark:spark-graphx_2.12:3.5.10`
- Compiling Scala Spark apps (Ex8, Ex11–13, Ex15): `scalac -classpath "$SPARK_HOME/jars/*" File.scala`
- Compiling MapReduce (Ex3–6): `javac -classpath "$(hadoop classpath)" -d classes *.java`

## Troubleshooting
- **No internet in Ubuntu / `0x8007054f` networking error**: remove `networkingMode=mirrored` from `C:\Users\<you>\.wslconfig`, run `wsl --shutdown` in PowerShell, reopen Ubuntu.
- **DataNode missing from `jps`**: usually a clusterID mismatch after a re-format. Fix (this deletes HDFS data): `bd-stop; rm -rf ~/hadoopdata/datanode/*; bd-start`.
- **Never** run `hdfs namenode -format` again after storing data.
- `scala: command not found`: open a new terminal, or run `source ~/.bashrc`.
