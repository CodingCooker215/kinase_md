# Importing openmm
#import open
from openmm import *
from openmm.app import *
from openmm.unit import *

#resume=0 if first time; 1 if resuming previous simulation
#first rerun=0; second rerun=1; etc

import numpy as np

class VelocityReporter(object):
	def __init__(self, file, reportInterval, topology):
		self._file = open(file, 'w')
		self._reportInterval = reportInterval
		self._num_atoms = topology.getNumAtoms()
		self._frame =  0
	def describeNextReport(self, simulation):
		steps = self._reportInterval - simulation.currentStep % self._reportInterval
		return (steps, False, True, False, False, None)
	def report(self, simulation, state):
		velocities = state.getVelocities(asNumpy=True)
		v = velocities.value_in_unit(nanometer/picosecond)
		# Write frame header
		self._file.write(f" Frame {self._frame}\n")
		self._file.write(f" Step {simulation.currentStep}\n")
		self._file.write(f" NumAtoms {self._num_atoms}\n")

		# Write velocity array
		np.savetxt(self._file, v, fmt="%.6f")

		self._file.write("\n")  # blank line between frames
		self._file.flush()
		self._frame += 1

def simulation(path, file_name, resume, resNum):	
	#pdb = PDBFile('/users/jhwang85/sim2/AukB_k215r_t232d_64_128_19_11.pdb')
	
	#general setting information
	steps=250000000
	equilibrationSteps = 5000000
	
	platform = Platform.getPlatformByName('CUDA') ##maybe try to implement parallel computing to increase efficiency
	platformProperties = {'Precision': 'single'}

	
	#simulation settings
	nonbondedMethod = PME	
	nonbondedCutoff = 1.0*nanometers
	ewaldErrorTolerance = 0.0005
	constraints = HBonds
	rigidWater = True
	constraintTolerance = 0.000001
	hydrogenMass = 1.5*amu
	dt = 0.002*picoseconds
	temperature = 300*kelvin
	friction = 1.0/picosecond
	forcefield = ForceField('amber14-all.xml', 'amber14/tip3p.xml')

	if resume==0:
		dcdReporter = DCDReporter(f'trajectory_{file_name}_npt.dcd', 25000)
		dataReporter = StateDataReporter(f'log_{file_name}_npt.txt', 1000, totalSteps=steps, step=True, speed=True, potentialEnergy=True, kineticEnergy=True, 			 
				totalEnergy=True,temperature=True,  separator='\t')
		EqulibriumDataReporter = StateDataReporter(f'log_equilibrium_{file_name}_npt.txt', 1000, totalSteps=steps, 
				step=True, speed=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,temperature=True, separator='\t')
		pdb = PDBFile(path)
		checkpointReporter = CheckpointReporter(f'checkpoint_{file_name}_npt.chk', 10000)
		
		
		#building system
		print('Building system...')
		topology = pdb.topology
		positions = pdb.positions
		
		system = forcefield.createSystem(topology, nonbondedMethod=nonbondedMethod, nonbondedCutoff=nonbondedCutoff,
		    constraints=constraints, rigidWater=rigidWater, ewaldErrorTolerance=ewaldErrorTolerance, hydrogenMass=hydrogenMass)
		#add force
		integrator = LangevinMiddleIntegrator(temperature, friction, dt)
		integrator.setConstraintTolerance(constraintTolerance)
		
		simulation = Simulation(topology, system, integrator, platform, platformProperties)
		simulation.context.setPositions(positions)
		# Minimize and Equilibrate
		print('Performing energy minimization...')
		simulation.minimizeEnergy()
		
		barostat = MonteCarloBarostat(1.0*atmospheres, temperature, 100)
		system.addForce(barostat)
		
		simulation.context.reinitialize(preserveState=True)
		print("simulating")
		simulate(0, file_name, simulation, equilibrationSteps, EqulibriumDataReporter, dcdReporter, dataReporter, checkpointReporter, steps, system)

def simulate(currStep, file_name, simulation, equilibrationSteps, EqulibriumDataReporter, dcdReporter, dataReporter, checkpointReporter, steps, system):
	# Integration Options

	dt = 0.002*picoseconds
	temperature = 300*kelvin
	friction = 1.0/picosecond
	pressure = 1.0*atmospheres
	barostatInterval = 100

	print('Equilibrating...')
	#note: don't have to re-equilibriaute if sim terminated via program//not intruppted
	simulation.context.setVelocitiesToTemperature(temperature)
	#i added code below
	#	simulation.context.setPositions(positions)
	simulation.reporters.append(EqulibriumDataReporter)
	simulation.step(equilibrationSteps)
	print('Simulating...')
	#velocityReporter = VelocityReporter(f'velocity_{file_name}_npt.txt',25000, simulation.topology)

	simulation.reporters.append(velocityReporter)	
	simulation.reporters.append(dcdReporter)
	simulation.reporters.append(dataReporter)
	simulation.reporters.append(checkpointReporter)
	with open(f'{file_name}_npt.pdb', 'w') as output:
		PDBFile.writeFile(simulation.topology, simulation.context.getState(getPositions=True).getPositions(),output)
	# save a serialized version of the system. This stores the forcefield parameters.
	with open(f'system_{file_name}_npt.xml', 'w') as output:
		output.write(XmlSerializer.serialize(system))
	simulation.currentStep = currStep
	simulation.step(steps)
	print(simulation.currentStep)



