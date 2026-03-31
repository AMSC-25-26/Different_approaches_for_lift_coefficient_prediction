#include "CFD_LifeX.hpp"

#include <iostream>

int main() {
#ifdef DEAL_II_WITH_TRILINOS
  std::cout << "[test_sacado] Trilinos/Sacado support appears enabled." << std::endl;
#else
  std::cout << "[test_sacado] Trilinos/Sacado support not enabled in this build." << std::endl;
#endif

  CFD_LifeX solver;
  std::cout << "[test_sacado] CFD_LifeX object created successfully." << std::endl;
  return 0;
}
