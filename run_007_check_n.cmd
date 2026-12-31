@echo off
setlocal
call "%~dp0run_007_live_n.cmd" --check-routes --seconds 60 %*
