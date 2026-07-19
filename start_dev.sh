#! /usr/bin/env sh
set -ex

HOST=${HOST:-0.0.0.0}
PORT=${PORT:-5555}
LOG_LEVEL=${LOG_LEVEL:-info}

workdir="$(pwd)"
confdir="$(pwd)/config"

export PYTHONDONTWRITEBYTECODE=1 
export APP_CONF_DIR="$(pwd)/config"
export DS_CONF_DIR=$APP_CONF_DIR
export MY_HOME="$(pwd)"
export FOLDER=""    # insert here what needed

#Uvicorn
cd $workdir
exec uvicorn --host $HOST --reload --port $PORT --log-level $LOG_LEVEL  --app-dir "${workdir}" --log-config "${workdir}/config/uvicorn_conf.yaml" "main:app"
