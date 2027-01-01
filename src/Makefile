CXX ?= g++
LTO_FLAGS ?= -flto=auto
CXXFLAGS ?= -O3 -std=c++17 -march=x86-64-v3 -mpopcnt -fno-math-errno -fomit-frame-pointer $(LTO_FLAGS) -pthread -Wall -Wextra -Werror
PGO_DIR = pgo_prof
TARGET = patiochess
SRC = main.cpp
HDRS = types.hpp bitboard.hpp position.hpp movegen.hpp evaluate.hpp tt.hpp dfpn.hpp abdada.hpp search.hpp misc.hpp selftest.hpp nnue/nnue.hpp

all: $(TARGET)

$(TARGET): $(SRC) $(HDRS)
	rm -rf $(PGO_DIR)
	$(CXX) $(CXXFLAGS) -fprofile-generate=$(PGO_DIR) $(SRC) -o $(TARGET)
	printf "bench\nquit\n" | ./$(TARGET) > /dev/null
	./$(TARGET) --search "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1" 14 500 1 > /dev/null
	./$(TARGET) --search "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7" 14 500 1 > /dev/null
	./$(TARGET) --search "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1" 16 500 1 > /dev/null
	./$(TARGET) --search "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1" 14 250 4 > /dev/null
	./$(TARGET) --search "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7" 14 250 4 > /dev/null
	$(CXX) $(CXXFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction $(SRC) -o $(TARGET)
	rm -rf $(PGO_DIR) *.gcda

nopgo: $(SRC) $(HDRS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -rf $(TARGET) $(PGO_DIR) *.gcda

.PHONY: all nopgo clean
