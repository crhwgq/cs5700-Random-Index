# This wrapper prevents a student from merely exiting zero on any function...
expected_retcode := $(shell bash -c 'echo $$(((RANDOM % 250) + 5))')

pass: ../../src/*
	actual_retcode=$$(python3 unit.py "$(expected_retcode)") && \
	[ $$actual_retcode -eq "$(expected_retcode)" ] && echo 100 >pass \
	|| ([[ "$$IS_PIPELINE" ]] && exit 1 \
	|| (echo "Press enter to debug:" && read && $(MAKE) debug && exit 1))

.PHONY: debug
debug:
	pudb unit.py 123
