#!/bin/sh
# Only the isolated publication job receives this existing credential.
case "$1" in
  *Username*) printf '%s\n' 'x-access-token' ;;
  *Password*) printf '%s\n' "$UPSTREAM_SYNC_TOKEN" ;;
  *) exit 1 ;;
esac
