.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

CXX ?= g++
CC ?= gcc
DA_PRECISION ?= double
ifeq ($(DA_PRECISION),extended)
DA_PRECISION_FLAGS := -DDA_MASS_DOUBLE=0
else ifeq ($(DA_PRECISION),double)
DA_PRECISION_FLAGS := -DDA_MASS_DOUBLE=1
else
$(error DA_PRECISION must be extended or double)
endif
CPU_TUNING ?= native
ifeq ($(CPU_TUNING),native)
CPU_FLAGS := -march=native -mtune=native
else ifeq ($(CPU_TUNING),generic)
CPU_FLAGS := -march=x86-64 -mtune=generic
else
$(error CPU_TUNING must be native or generic)
endif
override CPPFLAGS += -I.
ifneq ($(origin CXXFLAGS),command line)
override CXXFLAGS += -O3 -std=c++17 -DNDEBUG
endif
ifneq ($(origin CFLAGS),command line)
override CFLAGS += -O3 -std=c11 -DNDEBUG
endif
LDFLAGS ?=
LDLIBS ?=

BUILD_DIR := build
DA_PRECISION_FILE := $(BUILD_DIR)/.da-precision
SAVED_DA_PRECISION := $(strip $(shell cat $(DA_PRECISION_FILE) 2>/dev/null))
ifneq ($(SAVED_DA_PRECISION),$(DA_PRECISION))
.PHONY: $(DA_PRECISION_FILE)
endif
CPU_TUNING_FILE := $(BUILD_DIR)/.cpu-tuning
SAVED_CPU_TUNING := $(strip $(shell cat $(CPU_TUNING_FILE) 2>/dev/null))
ifneq ($(SAVED_CPU_TUNING),$(CPU_TUNING))
.PHONY: $(CPU_TUNING_FILE)
endif
PROGRAMS := samplerCompareRepeated voterRepeated_bin EGTRepeated_bin
CPP_SOURCES := samplerCompareRepeated.cpp voterRepeated.cpp EGTRepeated.cpp egt/alg.cpp egt/configParser.cpp
CPP_OBJECTS := $(addprefix $(BUILD_DIR)/,$(CPP_SOURCES:.cpp=.o))
DSFMT_OBJECT := $(BUILD_DIR)/SFMT/dSFMT/dSFMT.o
OBJECTS := $(CPP_OBJECTS) $(DSFMT_OBJECT)
DEPENDENCIES := $(OBJECTS:.o=.d)

.PHONY: all sampler voter egt clean help print-cpu-flags print-da-precision print-da-precision-flags

all: $(PROGRAMS)

sampler: samplerCompareRepeated

voter: voterRepeated_bin

egt: EGTRepeated_bin

samplerCompareRepeated: $(BUILD_DIR)/samplerCompareRepeated.o $(DSFMT_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -pthread -o $@

voterRepeated_bin: $(BUILD_DIR)/voterRepeated.o $(BUILD_DIR)/egt/configParser.o $(DSFMT_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -pthread -o $@

EGTRepeated_bin: $(BUILD_DIR)/EGTRepeated.o $(BUILD_DIR)/egt/alg.o $(BUILD_DIR)/egt/configParser.o $(DSFMT_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -pthread -o $@

$(CPU_TUNING_FILE):
	@mkdir -p $(@D)
	@printf '%s\n' '$(CPU_TUNING)' > $@

$(DA_PRECISION_FILE):
	@mkdir -p $(@D)
	@printf '%s\n' '$(DA_PRECISION)' > $@

$(BUILD_DIR)/%.o: %.cpp Makefile $(CPU_TUNING_FILE) $(DA_PRECISION_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(CPU_FLAGS) $(DA_PRECISION_FLAGS) -pthread -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: %.c Makefile $(CPU_TUNING_FILE)
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(CPU_FLAGS) -MMD -MP -c $< -o $@

print-cpu-flags:
	@printf '%s\n' '$(CPU_FLAGS)'

print-da-precision:
	@printf '%s\n' '$(DA_PRECISION)'

print-da-precision-flags:
	@printf '%s\n' '$(DA_PRECISION_FLAGS)'

clean:
	$(RM) $(OBJECTS) $(DEPENDENCIES) $(PROGRAMS) $(CPU_TUNING_FILE) $(DA_PRECISION_FILE)

help:
	@printf '%s\n' \
		'make          Build all three executables with -O3 and native CPU tuning (default)' \
		'make CPU_TUNING=generic  Build for generic x86-64 instead of this CPU' \
		'make DA_PRECISION=extended  Opt into extended DA mass arithmetic (default: double)' \
		'make -j2      Build with two parallel jobs' \
		'make sampler  Build samplerCompareRepeated' \
		'make voter    Build voterRepeated_bin' \
		'make egt      Build EGTRepeated_bin' \
		'make clean    Remove generated objects, dependencies and executables'

-include $(DEPENDENCIES)
