#!/usr/bin/env bash
# Download the Franka Panda model from MuJoCo Menagerie and make the torque-controlled version.
set -e
cd "$(dirname "$0")/.."
if [ ! -d /tmp/mujoco_menagerie ]; then
  git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git /tmp/mujoco_menagerie
fi
cp -rn /tmp/mujoco_menagerie/franka_emika_panda/* models/
python scripts/make_torque_panda.py
echo "Models ready."
