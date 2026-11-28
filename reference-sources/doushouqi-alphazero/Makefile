CXX = clang++
CXXFLAGS = -std=c++17 -Wall -Wextra -O2 -Wno-bitwise-instead-of-logical

play: play.cc cpp/core/position.cc
	$(CXX) $(CXXFLAGS) -o $@ play.cc cpp/core/position.cc

clean:
	rm -f play

.PHONY: clean
