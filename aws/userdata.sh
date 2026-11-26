#!/bin/bash
# Boot script for the undertone GPU box. launch.sh fills in __MINUTES__.
# The box is launched with instance-initiated-shutdown-behavior=terminate, so this
# shutdown ends the instance and deletes its disk. Anything not fetched by fetch.sh is lost.
shutdown -h +__MINUTES__
