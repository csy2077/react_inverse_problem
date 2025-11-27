import subprocess
def code_development_env(llm_input, working_file_path, command, cwd_location):
    with open(working_file_path, 'w', encoding='utf-8') as f:
                f.write(llm_input)
    ## TODO:need to revise the reflexation process!!
    # print("command", command)
    # print("cwd", cwd_location)
    exec_result = subprocess.run(command,
                                timeout=30000,
                                capture_output=True,
                                text=True,
                                encoding='utf-8',
                                cwd = cwd_location,
                                )
    # 1. Check if the script itself crashed (e.g., syntax error, module not found)
    # The traceback for this will be in stderr.
    if exec_result.returncode != 0:
        # print("\n--- error1: wrong running code STDERR (Error Traceback) ---")
        # print(exec_result.stdout)
        result = {"status": "FAIL", "error":exec_result.stderr}


    # 2. Check if the tests passed
    # We look for the specific success message in the standard output.
    elif "✅ PASS" in exec_result.stdout:
        # print("--- TEST PASSED ---")
        # print("\n--- STDOUT ---")
        # print(exec_result.stdout)
        result = {"status": "SUCCESS", "error": None}

    # 3. If it ran (returncode 0) but didn't pass, it's a test failure
    else:
        # print("--- TEST FAILED (Mismatch or Exception) ---")
        # print("The script ran, but the outputs did not match the ground truth.")
        
        # # The "mismatch info" you want is already captured in stdout/stderr
        # print("\n--- STDOUT (Failure Details) ---")
        # print(exec_result.stdout)
        result = {"status": "FAIL", "error":exec_result.stderr}
    # print(result)
    # assert 1==0
    with open(working_file_path, 'w', encoding='utf-8') as f:
        f.write('')
    return result, llm_input