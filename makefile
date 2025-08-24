# Makefile

CXX = g++
CXXFLAGS = -Wall -O3 -march=native -fopenmp

SRC = main.cpp execute.cpp hidden_layer.cpp consts.cpp fcl_layer.cpp backprop_conv.cpp backprop_fcl.cpp
OBJ = $(SRC:.cpp=.o)
EXEC = run.exe

all: $(EXEC)

$(EXEC): $(OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $<

run: $(EXEC)
	./$(EXEC)

clean:
	rm -f $(OBJ) $(EXEC)
