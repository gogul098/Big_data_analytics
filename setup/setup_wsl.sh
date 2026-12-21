#!/usr/bin/env bash
# =============================================================================
# 22AIE312 Big Data Analytics - one-shot environment setup for Ubuntu (WSL)
#
#   Java     : OpenJDK 17
#   Hadoop   : 3.5.0   (pseudo-distributed, HDFS at hdfs://localhost:9000)
#   Scala    : 2.12.18 (via SDKMAN)
#   Spark    : 3.5.10  (built for Scala 2.12, at /opt/spark, GraphX/MLlib included)
#   MongoDB  : 8.0 Community Server + mongosh
#   Python   : pandas, matplotlib (Ex1)
#
# Usage (inside Ubuntu):   sudo bash setup_wsl.sh
# Safe to re-run: every step checks what is already installed.
# =============================================================================
set -euo pipefail

HADOOP_VER=3.5.0
SPARK_VER=3.5.10
SCALA_VER=2.12.18
MONGO_SERIES=8.0

[ "$(id -u)" -eq 0 ] || { echo "Run with sudo:  sudo bash $0"; exit 1; }
U="${TARGET_USER:-${SUDO_USER:-}}"
[ -n "$U" ] && [ "$U" != root ] || { echo "Cannot detect your Linux user. Run: sudo bash $0  (not as root directly), or set TARGET_USER=<name>"; exit 1; }
H=$(getent passwd "$U" | cut -d: -f6)
asuser(){ sudo -H -u "$U" bash -c "$*"; }
log(){ echo -e "\n\033[1;36m==> $*\033[0m"; }
export DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------------- packages
log "Installing base packages (JDK 17, ssh, tools, python libs)"
apt-get update -y
apt-get install -y openjdk-17-jdk openssh-server openssh-client curl wget zip unzip \
  nano rsync gnupg ca-certificates netcat-openbsd python3 python3-pip python3-pandas python3-matplotlib
JAVA17=/usr/lib/jvm/java-17-openjdk-amd64
[ -x "$JAVA17/bin/java" ] || { echo "JDK 17 missing at $JAVA17"; exit 1; }

# ---------------------------------------------------------------- download helper
fetch(){ # fetch <relative apache path> <out file>
  for base in https://dlcdn.apache.org https://downloads.apache.org https://archive.apache.org/dist; do
    if wget -q --show-progress -O "$2" "$base/$1"; then return 0; fi
  done
  echo "Download failed: $1"; return 1
}

# ---------------------------------------------------------------- Hadoop
if [ ! -x /usr/local/hadoop/bin/hadoop ]; then
  log "Downloading Hadoop $HADOOP_VER (large file, be patient)"
  fetch "hadoop/common/hadoop-$HADOOP_VER/hadoop-$HADOOP_VER.tar.gz" /tmp/hadoop.tgz
  tar -xzf /tmp/hadoop.tgz -C /usr/local
  mv "/usr/local/hadoop-$HADOOP_VER" /usr/local/hadoop
  rm -f /tmp/hadoop.tgz
else
  log "Hadoop already present: $(/usr/local/hadoop/bin/hadoop version 2>/dev/null | head -1 || echo '?')"
fi
chown -R "$U:$U" /usr/local/hadoop

log "Configuring Hadoop (pseudo-distributed)"
HC=/usr/local/hadoop/etc/hadoop
for f in core-site.xml hdfs-site.xml hadoop-env.sh; do [ -f "$HC/$f.orig" ] || cp "$HC/$f" "$HC/$f.orig"; done
cat > "$HC/core-site.xml" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property><name>fs.defaultFS</name><value>hdfs://localhost:9000</value></property>
  <property><name>hadoop.tmp.dir</name><value>$H/hadoopdata/tmp</value></property>
</configuration>
EOF
cat > "$HC/hdfs-site.xml" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property><name>dfs.replication</name><value>1</value></property>
  <property><name>dfs.namenode.name.dir</name><value>file://$H/hadoopdata/namenode</value></property>
  <property><name>dfs.datanode.data.dir</name><value>file://$H/hadoopdata/datanode</value></property>
</configuration>
EOF
sed -i '/^export JAVA_HOME=/d' "$HC/hadoop-env.sh"
echo "export JAVA_HOME=$JAVA17" >> "$HC/hadoop-env.sh"
chown -R "$U:$U" "$HC"
asuser "mkdir -p '$H/hadoopdata/namenode' '$H/hadoopdata/datanode' '$H/hadoopdata/tmp'"

# ---------------------------------------------------------------- SSH (start-dfs.sh needs ssh localhost)
log "Setting up passwordless SSH to localhost"
asuser "mkdir -p ~/.ssh && chmod 700 ~/.ssh
  [ -f ~/.ssh/id_rsa ] || ssh-keygen -t rsa -N '' -f ~/.ssh/id_rsa -q
  touch ~/.ssh/authorized_keys
  grep -qF \"\$(cat ~/.ssh/id_rsa.pub)\" ~/.ssh/authorized_keys || cat ~/.ssh/id_rsa.pub >> ~/.ssh/authorized_keys
  chmod 600 ~/.ssh/authorized_keys
  ssh-keyscan -H localhost 127.0.0.1 0.0.0.0 >> ~/.ssh/known_hosts 2>/dev/null || true" || true
service ssh start >/dev/null 2>&1 || true
asuser "ssh-keyscan -H localhost 127.0.0.1 0.0.0.0 >> ~/.ssh/known_hosts 2>/dev/null" || true

# ---------------------------------------------------------------- Spark
if [ ! -x /opt/spark/bin/spark-submit ]; then
  log "Downloading Spark $SPARK_VER (Scala 2.12 build)"
  fetch "spark/spark-$SPARK_VER/spark-$SPARK_VER-bin-hadoop3.tgz" /tmp/spark.tgz
  tar -xzf /tmp/spark.tgz -C /opt
  rm -rf /opt/spark && mv "/opt/spark-$SPARK_VER-bin-hadoop3" /opt/spark
  rm -f /tmp/spark.tgz
else
  log "Spark already present at /opt/spark"
fi
[ -f /opt/spark/conf/log4j2.properties ] || { cp /opt/spark/conf/log4j2.properties.template /opt/spark/conf/log4j2.properties
  sed -i 's/^rootLogger.level = info/rootLogger.level = warn/' /opt/spark/conf/log4j2.properties; }
chown -R "$U:$U" /opt/spark

# ---------------------------------------------------------------- Scala via SDKMAN
log "Installing SDKMAN + Scala $SCALA_VER"
asuser '[ -d ~/.sdkman ] || curl -s "https://get.sdkman.io?rcupdate=false" | bash'
asuser "set +u; source ~/.sdkman/bin/sdkman-init.sh
  export sdkman_auto_answer=true
  sdk list scala >/dev/null 2>&1 || true
  [ -d ~/.sdkman/candidates/scala/$SCALA_VER ] || sdk install scala $SCALA_VER
  sdk default scala $SCALA_VER"

# ---------------------------------------------------------------- MongoDB
if ! command -v mongod >/dev/null; then
  log "Installing MongoDB $MONGO_SERIES + mongosh"
  CODENAME=$(. /etc/os-release; echo "$VERSION_CODENAME")
  curl -fsSL "https://pgp.mongodb.com/server-$MONGO_SERIES.asc" | gpg --dearmor --yes -o "/usr/share/keyrings/mongodb-server-$MONGO_SERIES.gpg"
  echo "deb [ arch=amd64,arm64 signed-by=/usr/share/keyrings/mongodb-server-$MONGO_SERIES.gpg ] https://repo.mongodb.org/apt/ubuntu $CODENAME/mongodb-org/$MONGO_SERIES multiverse" \
    > "/etc/apt/sources.list.d/mongodb-org-$MONGO_SERIES.list"
  apt-get update -y && apt-get install -y mongodb-org
else
  log "MongoDB already installed: $(mongod --version | head -1)"
fi

# ---------------------------------------------------------------- environment (~/.bashrc)
log "Writing environment block to ~/.bashrc"
BRC="$H/.bashrc"
cp "$BRC" "$BRC.bak.bigdata" 2>/dev/null || true
sed -i '/# >>> bigdata-lab >>>/,/# <<< bigdata-lab <<</d' "$BRC"
# comment out older conflicting JAVA_HOME / HADOOP lines written by hand earlier
sed -i -E 's@^(export (JAVA_HOME|HADOOP_HOME|SPARK_HOME)=.*)$@# (disabled by bigdata setup) \1@' "$BRC"
sed -i -E 's@^(export PATH=\$(JAVA_HOME|HADOOP_HOME|SPARK_HOME)/.*)$@# (disabled by bigdata setup) \1@' "$BRC"
cat >> "$BRC" <<'EOF'
# >>> bigdata-lab >>>
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export HADOOP_HOME=/usr/local/hadoop
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop
export SPARK_HOME=/opt/spark
export PYSPARK_PYTHON=python3
export PATH=$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$SPARK_HOME/bin:$PATH
export SDKMAN_DIR="$HOME/.sdkman"
[ -s "$SDKMAN_DIR/bin/sdkman-init.sh" ] && source "$SDKMAN_DIR/bin/sdkman-init.sh"
export SCALA_HOME="$SDKMAN_DIR/candidates/scala/current"
export PATH=$HOME/.local/bin:$PATH
# <<< bigdata-lab <<<
EOF
chown "$U:$U" "$BRC"

# ---------------------------------------------------------------- helper commands
log "Installing helper commands: bd-start, bd-stop, bd-check"
cat > /usr/local/bin/bd-start <<'EOF'
#!/usr/bin/env bash
# Start SSH, HDFS and MongoDB for the lab session
source ~/.bashrc >/dev/null 2>&1 || true
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 HADOOP_HOME=/usr/local/hadoop
export PATH=$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$PATH
sudo service ssh start
if jps | grep -q NameNode; then echo "HDFS already running"; else start-dfs.sh; fi
hdfs dfsadmin -safemode wait >/dev/null 2>&1 || true
hdfs dfs -mkdir -p /user/$USER 2>/dev/null || true
if pgrep -x mongod >/dev/null; then echo "MongoDB already running"
elif command -v systemctl >/dev/null && systemctl is-system-running >/dev/null 2>&1 || [ "$(ps -p 1 -o comm=)" = systemd ]; then sudo systemctl start mongod
else sudo -u mongodb mongod --config /etc/mongod.conf --fork --logpath /var/log/mongodb/mongod.log; fi
jps
echo "HDFS web UI: http://localhost:9870   |  MongoDB: mongodb://localhost:27017"
EOF
cat > /usr/local/bin/bd-stop <<'EOF'
#!/usr/bin/env bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 HADOOP_HOME=/usr/local/hadoop
export PATH=$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$PATH
stop-dfs.sh
if [ "$(ps -p 1 -o comm=)" = systemd ]; then sudo systemctl stop mongod; else sudo pkill mongod; fi
EOF
cat > /usr/local/bin/bd-check <<'EOF'
#!/usr/bin/env bash
source ~/.bashrc >/dev/null 2>&1
ok(){ printf "  \033[32m%-10s\033[0m %s\n" "$1" "$2"; }; bad(){ printf "  \033[31m%-10s\033[0m %s\n" "$1" "$2"; }
echo "Big Data Lab environment check"
v=$(java -version 2>&1 | head -1) && ok java "$v" || bad java missing
v=$(hadoop version 2>/dev/null | head -1) && ok hadoop "$v" || bad hadoop missing
v=$(scala -version 2>&1 | tail -1) && ok scala "$v" || bad scala missing
v=$(spark-submit --version 2>&1 | grep -E "version [0-9]|Scala version" | tr -s ' ' | paste -sd' ') && ok spark "$v" || bad spark missing
v=$(mongod --version 2>/dev/null | head -1) && ok mongod "$v" || bad mongod missing
v=$(mongosh --version 2>/dev/null) && ok mongosh "$v" || bad mongosh missing
v=$(python3 -c "import pandas,matplotlib;print('pandas',pandas.__version__,'matplotlib',matplotlib.__version__)" 2>&1) && ok python "$v" || bad python "$v"
echo "Running services:"; jps | grep -vE "Jps" | sed 's/^/  /'; pgrep -x mongod >/dev/null && echo "  mongod" || echo "  (mongod not running - run bd-start)"
EOF
chmod +x /usr/local/bin/bd-start /usr/local/bin/bd-stop /usr/local/bin/bd-check

# ---------------------------------------------------------------- format NameNode only once
if [ -z "$(ls -A "$H/hadoopdata/namenode" 2>/dev/null)" ]; then
  log "Formatting the HDFS NameNode (first time only)"
  asuser "JAVA_HOME=$JAVA17 /usr/local/hadoop/bin/hdfs namenode -format -force -nonInteractive" 2>&1 | tail -3
else
  log "NameNode already formatted - keeping existing HDFS data"
fi

log "Setup finished. Open a NEW Ubuntu terminal, then run:  bd-start  &&  bd-check"
