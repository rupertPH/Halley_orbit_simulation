CC := gcc

LIB_NAME := solver/solver_lib.so
LIB_NAME_ADAPTIVE := solver/solver_adaptive_step_lib.so

CFLAGS  := -pedantic -Wall -std=c23 -fPIC -g -O2 

# macOS (install_name) + fallback na Linux
LDFLAGS := -shared

# --- SOURCES ---
SRC := solver/solver.c
SRC_ADAPTIVE := solver/solver_adaptive_step.c

OBJ := $(SRC:.c=.o)
OBJ_ADAPTIVE := $(SRC_ADAPTIVE:.c=.o)

# --- BUILD ALL ---
all: $(LIB_NAME) $(LIB_NAME_ADAPTIVE)

# --- STANDARD LIB ---
$(LIB_NAME): $(OBJ)
	$(CC) $(LDFLAGS) -o $@ $^

# --- ADAPTIVE LIB ---
$(LIB_NAME_ADAPTIVE): $(OBJ_ADAPTIVE)
	$(CC) $(LDFLAGS) -o $@ $^

# --- OBJECTS ---
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# --- RUNS ---
simulate: $(LIB_NAME)
	python3 run/simulate.py

simulate_adaptive: $(LIB_NAME_ADAPTIVE)
	python3 run/simulate_adaptive_step.py

# --- CLEAN ---
clean:
	rm -f $(OBJ) $(OBJ_ADAPTIVE) $(LIB_NAME) $(LIB_NAME_ADAPTIVE)

.PHONY: all clean simulate simulate_adaptive