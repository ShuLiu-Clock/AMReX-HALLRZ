#include <AMReX.H>
#include "MyTest.H"

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        MyTest test;
        test.solve();
        test.checkError();
    }
    amrex::Finalize();
}
