#!/bin/bash
grep -h -E 'ssh|192\.168\.1\.|Kedio' ~/.bash_history 2>/dev/null | tail -60
