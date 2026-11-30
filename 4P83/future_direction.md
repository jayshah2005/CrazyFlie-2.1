1. Try going higher than needed and then fly down faster
2. use tan h instead of fasttan h
3. Command speed is between [-1, 1] and then is converted to rpm but is rpm for 1 different for 100% battery compared to 50% (battery slag should be default, output should be rpm and then we adapt the commands to reach that rpm)
4. esc idle should just be default
5. air drag, lag range, and gain wander should just be default. Do not have them as options since they are not options
6. remove positional glitches since its based on a one off lighthouse glitch
7. identify the ground effect
8. Summarize all these measurements in one single script
9. why apply L2F_DR_SCALE in domain randomization. It says it prevents learning but l2f was able to learn with it.
10. maybe remove termination condition for any axis rotating faster than 34.9rad
11. if its ends successfully at the right place, we should always reward it
12. How is gyro noise correlated in time on the drone?
13. Simulate telemetry drops and radio effects in training
14. Try sigmoid as well for motor speed commands
15. Maybe test out last 3, 2, and 1 action history
16. Is the weight curriculum actually helpful?
17. Add reward for reaching the target instead of a survival bonus (one time reward higher than landing reward)
18. crash penalty can be 800? or maybe even -math.inf