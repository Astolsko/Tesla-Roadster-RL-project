# Everything that can be done here has a command. `make help` lists them.
include versions.env

# The conda environment: the active one if it is ours, otherwise the one in ~/miniforge3. For any other place add ENV_DIR=<folder>.
ENV_DIR ?= $(if $(filter $(CONDA_ENV),$(CONDA_DEFAULT_ENV)),$(CONDA_PREFIX),$(HOME)/miniforge3/envs/$(CONDA_ENV))
export ENV_DIR
PY := $(ENV_DIR)/bin/python
# Every command uses the Python code of its own folder, also in a second copy of the project, or when the folder has moved since `make setup`.
export PYTHONPATH := $(CURDIR)/python

.DEFAULT_GOAL := help
.PHONY: help setup smoke build test test-rules test-physics test-simulation test-practice test-python test-training play train resume tensorboard monitor eval plots page showcase watch video crowd sequence \
	teach compare retention luck critic graphs manoeuvres course course-flights bench

CONFIG ?= configs/Drive.yaml
SEED ?= 1
MINUTES ?= 180
need_run = $(if $(RUN),,$(error Say which run, for example: make $@ RUN=Drive_s1))

help: ## List the commands
	@awk -F':.*## ' '/^##@/ {printf "\n%s\n", substr($$0, 5)} /^[a-z_-]+:.*## / {printf "  make %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

##@ Getting started

setup: ## Install ML-Agents and the Python environment (once)
	@env -u PYTHONPATH scripts/setup.sh

build: ## Build the app with Unity, into builds/RocketCar.app
	@scripts/unity_batch.sh unity build --expect-build -buildTarget StandaloneOSX -executeMethod BuildScripts.BuildMacOS

play: ## Open the app: drive yourself, or let a trained brain drive
	@open builds/RocketCar.app

##@ Training a brain and looking at it

train: ## Train RUN=<new id> [CONFIG=configs/Drive.yaml PARENT=<run> SEED=1 MINUTES=180 ARGS=...]
	$(need_run)@$(PY) -m rocketcar.train $(CONFIG) --run $(RUN) --seed $(SEED) --minutes $(MINUTES) $(if $(PARENT),--parent $(PARENT)) $(ARGS)

resume: ## Go on with RUN=<id> where it stopped, with the settings it had [MINUTES=180 for the whole run]
	$(need_run)@$(PY) -m rocketcar.train --run $(RUN) --resume --minutes $(MINUTES) $(ARGS)

tensorboard: ## Open the live curves of all runs in the browser
	@$(PY) -m rocketcar.board $(if $(filter 0,$(BROWSER)),--no-browser)

monitor: ## Follow a training: live curves, a picture and a line of numbers every 2 minutes [RUN=<id>]
	@$(PY) -m rocketcar.monitor $(RUN)

watch: ## Watch 60 cars drive with the brains of RUN=<id>, also while it trains
	$(need_run)@scripts/watch.sh $(RUN)

eval: ## Test the brains of RUN=<id> on starts that training never used
	$(need_run)@caffeinate -i $(PY) -m rocketcar.evaluate $(RUN) $(ARGS)

plots: ## Draw all graphs of RUN=<id>
	$(need_run)@$(PY) -m rocketcar.plots $(RUN) $(ARGS)

video: ## Film sixty cars with the brains of RUN=<id>, from untrained to final
	$(need_run)@$(PY) -m rocketcar.film $(RUN)

crowd: ## One picture of 60 cars with each of the brains of RUN=<id>
	$(need_run)@$(PY) -m rocketcar.crowd_pictures $(RUN)

sequence: ## One picture of a whole drive of the final brain of RUN=<id>
	$(need_run)@$(PY) -m rocketcar.sequence $(RUN)

page: ## Put everything about RUN=<id> on one page, artifacts/<id>/README.md [ARGS=--publish for a copy in results/]
	$(need_run)@$(PY) -m rocketcar.gallery $(RUN) $(ARGS)

showcase: ## Choose brains of RUN=<id> for the app to carry; then make build
	$(need_run)@$(PY) -m rocketcar.showcase $(RUN)

##@ Going further

TEACHERS ?= Drive=Drive_s1 Zigzag=Zigzag_s1 Wall=Wall_s1 Roll=Roll_s1 Loop=Loop_s1 Ceiling=Ceiling_s1 Hole=Hole_s1 Slot=Slot_s1 CarPark=CarPark_s1 Traffic=Traffic_s1

teach: ## Teach one new brain RUN=<new id> what the brains of all small levels can do
	$(need_run)@caffeinate -i $(PY) -m rocketcar.teach $(RUN) --teachers $(TEACHERS) $(ARGS)

compare: ## Draw the graphs that compare runs with each other (listed in python/rocketcar/plots_project.py)
	@$(PY) -m rocketcar.plots_project

retention: ## Test the brain of every level on every level: what has it forgotten?
	@$(PY) -m rocketcar.retention $(ARGS)

luck: ## What does a car manage by luck, before any training? [LEVEL=Drive]
	@$(PY) -m rocketcar.luck --level $(or $(LEVEL),Drive)

critic: ## What does the critic of RUN=<id> think situations are worth? On the levels Roll and Course [ARGS='--steps 5.6e6']
	$(need_run)@$(PY) -m rocketcar.critic $(RUN) $(ARGS)

graphs: ## Draw every graph of all runs again from saved data
	@$(PY) -m rocketcar.graphs $(ARGS)

manoeuvres: ## Fly, film and graph the scripted manoeuvres that prove what the car can do
	@scripts/film_manoeuvres.sh artifacts/manoeuvres
	@$(PY) -m rocketcar.plot_manoeuvres artifacts/manoeuvres

course: ## Take pictures of the levels and draw the map of the full course; after a change to the course
	@scripts/draw_course.sh

course-flights: ## Record the scripted pilot on the course, where practice starts; after a change to the course, the car or the pilot
	@scripts/unity_batch.sh "$$(scripts/unity_copy.sh b)" course_flights --tests PlayMode -testFilter RocketCarRL.Tests.SimulationTests.RecordCourseFlights

bench: ## Find the fastest training setting for this computer (13 minutes; run nothing else heavy)
	@caffeinate -i $(PY) -m rocketcar.bench $(ARGS)

##@ Checking the code

test: ## Run every test: rules, physics, simulation, Python, and short trainings
	@$(MAKE) -j6 test-rules test-physics test-simulation test-practice test-python test-training

smoke: ## Build and train Unity's own 3DBall example: does the installation work?
	@scripts/smoke_3dball.sh

# Only one Unity can use a project at a time, so the slower groups each have their own seat.
test-rules:
	@scripts/unity_batch.sh unity tests_rules --tests EditMode

test-physics:
	@scripts/unity_batch.sh "$$(scripts/unity_copy.sh a)" tests_physics --tests PlayMode -testFilter '!RocketCarRL.Tests.SimulationTests;!RocketCarRL.Tests.SpeedTests'

SIMULATION := RocketCarRL.Tests.SimulationTests

test-simulation:
	@scripts/unity_batch.sh "$$(scripts/unity_copy.sh b)" tests_simulation --tests PlayMode -testFilter '$(SIMULATION);!$(SIMULATION).MostPracticeStarts;!$(SIMULATION).RecordCourseFlights'

test-practice:
	@scripts/unity_batch.sh "$$(scripts/unity_copy.sh c)" tests_practice --tests PlayMode -testFilter '$(SIMULATION).MostPracticeStarts'

# One process per file, side by side.
test-python:
	@$(MAKE) -j4 $(patsubst python/tests/%.py,pytest-%,$(filter-out %/test_training.py %/test_evaluation.py %/test_several_levels.py,$(wildcard python/tests/test_*.py)))

# Each of the three trains a short run of its own.
test-training:
	@$(MAKE) -j3 pytest-test_training pytest-test_evaluation pytest-test_several_levels

pytest-%:
	@$(PY) -m pytest -q -c python/pytest.ini python/tests/$*.py
