#!/bin/bash

# Compile matmul.c with pthread
gcc -g -c -o matmul.o matmul.c -lpthread -mavx512f -W -Wall -O1

# Compile util.c
gcc -g -c -o util.o util.c

# Compile main.c and link with matmul and util
gcc -g -o main main.c matmul.o util.o -lpthread -mavx512f

# Clean up object files
rm matmul.o util.o

