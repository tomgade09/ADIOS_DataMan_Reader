#!/bin/bash
# This shim is meant to be the first thing called and doesn't need updates
# This allows updates to be made to start-server.sh and python scripts by
# simply pushing the changes to the github repo.
# TLDR: RUN THIS FIRST

cd /app
GIT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
git pull origin $GIT_BRANCH

# Check if first arg exists and equals "use_dot"
if [[ -n "$1" && "$1" == "use_dot" ]]; then
	echo "Running ./start-server.sh"
	./start-server.sh
else
	echo "Running source start-server.sh"
	source start-server.sh
fi
