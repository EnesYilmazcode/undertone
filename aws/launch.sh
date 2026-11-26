#!/bin/bash
# Launch one undertone GPU box as a spot instance that terminates itself.
#
# usage: bash aws/launch.sh NAME [INSTANCE_TYPE] [HOURS] [--on-demand]
#   NAME           tag and label, e.g. undertone-r19
#   INSTANCE_TYPE  default g5.2xlarge (A10G 24 GB, about $1 an hour on spot)
#   HOURS          auto-shutdown timer, default 4. Shutdown terminates the box.
#   --on-demand    skip spot (use when spot has no capacity)
#
# Why terminate and not stop: a stopped box keeps paying for its disk, and the
# old boxes (undertone-gpu..gpu4) were left stopped for days. Pull results first
# with aws/fetch.sh, because terminate deletes the disk.
set -euo pipefail

NAME=${1:?usage: launch.sh NAME [INSTANCE_TYPE] [HOURS] [--on-demand]}
TYPE=${2:-g5.2xlarge}
HOURS=${3:-4}
MARKET=spot
[ "${4:-}" = "--on-demand" ] && MARKET=on-demand

PROFILE=default
REGION=us-east-1
AMI=ami-012ba162b9cd2729c   # Deep Learning OSS Nvidia Driver AMI, PyTorch 2.7, Ubuntu 22.04
KEY=bismuth-render          # key pair; private key ~/.ssh/bismuth-render.pem
SG=sg-059f35cefe10aaeee
SUBNET=${SUBNET:-subnet-08b1d2c3e64e26e32}  # us-east-1c; set SUBNET to launch elsewhere when a zone is out of capacity

USERDATA=$(sed "s/__MINUTES__/$((HOURS * 60))/" "$(dirname "$0")/userdata.sh")  # the CLI base64-encodes this itself

if [ "$MARKET" = spot ]; then
  MARKET_OPTS='--instance-market-options MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}'
else
  MARKET_OPTS=''
fi

# shellcheck disable=SC2086
ID=$(aws ec2 run-instances --profile $PROFILE --region $REGION \
  --image-id $AMI --instance-type $TYPE --key-name $KEY \
  --security-group-ids $SG --subnet-id $SUBNET \
  --instance-initiated-shutdown-behavior terminate \
  --user-data "$USERDATA" $MARKET_OPTS \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=project,Value=undertone}]" \
  --query 'Instances[0].InstanceId' --output text)
echo "launched $ID ($TYPE, $MARKET, auto-terminates in ${HOURS}h)"

aws ec2 wait instance-running --profile $PROFILE --region $REGION --instance-ids "$ID"
IP=$(aws ec2 describe-instances --profile $PROFILE --region $REGION --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "running at $IP"
echo "ssh -i ~/.ssh/bismuth-render.pem ubuntu@$IP"
echo "next: bash aws/fetch.sh $IP $NAME   (before you terminate)"
